package handlers

import (
	"context"
	"database/sql"
	"encoding/csv"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/golang-migrate/migrate/v4"
	"github.com/gorilla/mux"
	"github.com/khryptorgraphics/novacron/backend/core/audit"
	_ "github.com/lib/pq"
)

// openSecurityTestDB creates a scratch database with every migration applied
// and drops it when the test ends. It skips when no postgres is reachable
// (FABRIC_PG*, as rbac_store_db_test.go).
func openSecurityTestDB(t *testing.T, name string) (*sql.DB, *migrate.Migrate) {
	t.Helper()
	admin, err := sql.Open("postgres", rbacPGDSN("postgres"))
	if err != nil {
		t.Skipf("skip: cannot open postgres admin connection: %v", err)
	}
	if err := admin.Ping(); err != nil {
		admin.Close()
		t.Skipf("skip: postgres not reachable: %v", err)
	}
	dbName := "novacron_it_security_" + name
	_, _ = admin.Exec(`DROP DATABASE IF EXISTS ` + dbName + ` WITH (FORCE)`)
	if _, err := admin.Exec(`CREATE DATABASE ` + dbName); err != nil {
		admin.Close()
		t.Fatalf("create database: %v", err)
	}
	t.Cleanup(func() {
		_, _ = admin.Exec(`DROP DATABASE IF EXISTS ` + dbName + ` WITH (FORCE)`)
		admin.Close()
	})
	m, err := migrate.New(migrationsSourceURL(t), rbacPGDSN(dbName))
	if err != nil {
		t.Fatalf("migrate.New: %v", err)
	}
	t.Cleanup(func() { m.Close() })
	if err := m.Up(); err != nil {
		t.Fatalf("migrate up: %v", err)
	}
	db, err := sql.Open("postgres", rbacPGDSN(dbName))
	if err != nil {
		t.Fatalf("open %s: %v", dbName, err)
	}
	t.Cleanup(func() { db.Close() })
	return db, m
}

func insertTestUser(t *testing.T, db *sql.DB, name, role string) string {
	t.Helper()
	var id string
	if err := db.QueryRow(`INSERT INTO users (username, email, password_hash, role, status)
		VALUES ($1::text, $1::text || '@example.test', 'x', $2, 'active') RETURNING id`, name, role).Scan(&id); err != nil {
		t.Fatalf("insert user %s: %v", name, err)
	}
	return id
}

// securityServer serves the security handlers over db exactly as the
// api-server wires them, as the authenticated user actorID.
func securityServer(db *sql.DB, actorID string) func(method, path, body string) *httptest.ResponseRecorder {
	logger := audit.NewAuditLogger(audit.NewDatabaseAuditStorage(db), nil, nil)
	h := NewSecurityHandlers(nil, logger).WithRBACStore(NewPostgresRBACStore(db)).WithScanHistory(db, "node-a")
	router := mux.NewRouter()
	h.RegisterRoutes(router)
	router.HandleFunc("/api/security/incidents", h.CreateSecurityIncident).Methods(http.MethodPost)
	router.HandleFunc("/api/security/events/{eventId}/acknowledge", h.AcknowledgeSecurityEvent).Methods(http.MethodPost)
	return func(method, path, body string) *httptest.ResponseRecorder {
		req := httptest.NewRequest(method, path, strings.NewReader(body))
		req = req.WithContext(context.WithValue(req.Context(), "user_id", actorID))
		rec := httptest.NewRecorder()
		router.ServeHTTP(rec, req)
		return rec
	}
}

func decodeBody(t *testing.T, rec *httptest.ResponseRecorder, want int, into interface{}) {
	t.Helper()
	if rec.Code != want {
		t.Fatalf("status %d (%s), want %d", rec.Code, rec.Body.String(), want)
	}
	if into != nil {
		if err := json.Unmarshal(rec.Body.Bytes(), into); err != nil {
			t.Fatalf("decode %s: %v", rec.Body.String(), err)
		}
	}
}

// TestAssignRolesAgainstPostgres: every catalog role and a custom role can be
// assigned; anything but one known role is refused without a write; assigned
// and built-in roles cannot be deleted; and the 000028 down migration collapses
// what the old enum cannot hold.
func TestAssignRolesAgainstPostgres(t *testing.T) {
	db, m := openSecurityTestDB(t, "roles")
	adminID := insertTestUser(t, db, "root", "admin")
	userID := insertTestUser(t, db, "target", "viewer")
	do := securityServer(db, adminID)
	rolesPath := "/api/security/rbac/user/" + userID + "/roles"
	storedRole := func(id string) string {
		t.Helper()
		var role string
		if err := db.QueryRow(`SELECT role FROM users WHERE id = $1`, id).Scan(&role); err != nil {
			t.Fatalf("read role: %v", err)
		}
		return role
	}

	decodeBody(t, do(http.MethodPost, "/api/security/rbac/roles", `{"id":"auditor","name":"Auditor","permissions":["audit.read"]}`), http.StatusCreated, nil)
	var catalog struct {
		Roles []RoleDefinition `json:"roles"`
	}
	decodeBody(t, do(http.MethodGet, "/api/security/rbac/roles", ""), http.StatusOK, &catalog)
	if len(catalog.Roles) != 7 {
		t.Fatalf("expected 6 built-in roles and auditor, got %#v", catalog.Roles)
	}
	for _, role := range catalog.Roles {
		var assigned struct {
			Roles []string `json:"roles"`
		}
		decodeBody(t, do(http.MethodPost, rolesPath, `{"roles":["`+role.ID+`"]}`), http.StatusOK, &assigned)
		if len(assigned.Roles) != 1 || assigned.Roles[0] != role.ID || storedRole(userID) != role.ID {
			t.Fatalf("assign %s: answered %v, stored %s", role.ID, assigned.Roles, storedRole(userID))
		}
		var effective struct {
			Permissions []string `json:"permissions"`
		}
		decodeBody(t, do(http.MethodGet, "/api/security/rbac/user/"+userID+"/permissions", ""), http.StatusOK, &effective)
		if len(effective.Permissions) != len(role.Permissions) {
			t.Fatalf("%s permissions: %v, want %v", role.ID, effective.Permissions, role.Permissions)
		}
	}

	decodeBody(t, do(http.MethodPost, rolesPath, `{"roles":["auditor"]}`), http.StatusOK, nil)
	for _, body := range []string{`{"roles":["admin","operator"]}`, `{"roles":[]}`, `{}`, `{"roles":["ghost"]}`} {
		if rec := do(http.MethodPost, rolesPath, body); rec.Code != http.StatusBadRequest {
			t.Fatalf("%s: status %d (%s), want 400", body, rec.Code, rec.Body.String())
		}
	}
	if got := storedRole(userID); got != "auditor" {
		t.Fatalf("a refused assignment changed the role to %s", got)
	}

	decodeBody(t, do(http.MethodDelete, "/api/security/rbac/roles/auditor", ""), http.StatusConflict, nil)
	decodeBody(t, do(http.MethodDelete, "/api/security/rbac/roles/viewer", ""), http.StatusConflict, nil)
	decodeBody(t, do(http.MethodPost, rolesPath, `{"roles":["super-admin"]}`), http.StatusOK, nil)
	decodeBody(t, do(http.MethodDelete, "/api/security/rbac/roles/auditor", ""), http.StatusNoContent, nil)

	customID := insertTestUser(t, db, "custom", "viewer")
	if _, err := db.Exec(`INSERT INTO roles (id, name) VALUES ('ops', 'Ops')`); err != nil {
		t.Fatalf("insert role: %v", err)
	}
	if _, err := db.Exec(`UPDATE users SET role = 'ops' WHERE id = $1`, customID); err != nil {
		t.Fatalf("assign ops: %v", err)
	}
	if err := m.Migrate(27); err != nil {
		t.Fatalf("migrate down to 27: %v", err)
	}
	var columnType string
	if err := db.QueryRow(`SELECT udt_name FROM information_schema.columns WHERE table_name = 'users' AND column_name = 'role'`).Scan(&columnType); err != nil || columnType != "user_role" {
		t.Fatalf("users.role type %q, err %v; want user_role", columnType, err)
	}
	if super, custom := storedRole(userID), storedRole(customID); super != "admin" || custom != "viewer" {
		t.Fatalf("down migration mapped super-admin to %s and ops to %s", super, custom)
	}
	if err := m.Up(); err != nil {
		t.Fatalf("migrate up again: %v", err)
	}
}

// TestAuditEventsPersistAcrossRestart: security audit events are written to
// audit_logs with the acting user, a fresh process reads them back through
// every audit-backed route, and they outlive the actor's account.
func TestAuditEventsPersistAcrossRestart(t *testing.T) {
	db, _ := openSecurityTestDB(t, "audit")
	adminID := insertTestUser(t, db, "root", "admin")
	targetID := insertTestUser(t, db, "target", "viewer")
	first := securityServer(db, adminID)
	var empty struct {
		Events []json.RawMessage `json:"events"`
	}
	decodeBody(t, first(http.MethodGet, "/api/security/audit/export", ""), http.StatusOK, &empty)
	if empty.Events == nil || len(empty.Events) != 0 {
		t.Fatalf("export of an empty log: %#v", empty.Events)
	}

	decodeBody(t, first(http.MethodPost, "/api/security/rbac/user/"+targetID+"/roles", `{"roles":["operator"]}`), http.StatusOK, nil)
	var created struct {
		IncidentID string `json:"incidentId"`
	}
	decodeBody(t, first(http.MethodPost, "/api/security/incidents",
		`{"title":"Escalation","description":"Seen on node-a,\nthen on the api","severity":"high","type":"intrusion","affectedSystems":["node-a","api"]}`),
		http.StatusCreated, &created)
	failure := &audit.AuditEvent{Resource: "2fa_verification", Action: audit.ActionRead, Result: audit.ResultFailure, Actor: targetID, IPAddress: "203.0.113.7"}
	if err := audit.NewAuditLogger(audit.NewDatabaseAuditStorage(db), nil, nil).LogEvent(context.Background(), failure); err != nil {
		t.Fatalf("log failure event: %v", err)
	}

	type eventsBody struct {
		Events []map[string]interface{} `json:"events"`
	}
	var assignment eventsBody
	decodeBody(t, first(http.MethodGet, "/api/security/audit/events?resource=user_roles", ""), http.StatusOK, &assignment)
	if len(assignment.Events) != 1 || assignment.Events[0]["user"] != adminID {
		t.Fatalf("role assignment audit: %#v, want one event by %s", assignment.Events, adminID)
	}
	assignmentID, _ := assignment.Events[0]["id"].(string)
	decodeBody(t, first(http.MethodPost, "/api/security/events/"+assignmentID+"/acknowledge", `{"note":"expected"}`), http.StatusOK, nil)

	// A restarted server: new handlers over the same database.
	second := securityServer(db, adminID)
	var trail eventsBody
	decodeBody(t, second(http.MethodGet, "/api/security/audit/events", ""), http.StatusOK, &trail)
	if len(trail.Events) != 4 {
		t.Fatalf("audit trail after restart: %#v", trail.Events)
	}

	var feed eventsBody
	decodeBody(t, second(http.MethodGet, "/api/security/events", ""), http.StatusOK, &feed)
	var acknowledged bool
	for _, event := range feed.Events {
		if event["id"] == assignmentID {
			acknowledged = event["acknowledged"] == true && event["acknowledged_by"] == adminID
		}
	}
	if !acknowledged {
		t.Fatalf("acknowledgement lost: %#v", feed.Events)
	}

	// The live stream sends the same ids and results, so a client merges them.
	stream := NewSecurityHandlers(nil, audit.NewAuditLogger(audit.NewDatabaseAuditStorage(db), nil, nil)).buildSecurityEvents(context.Background(), 20)
	results := map[string]string{}
	for _, event := range stream {
		results[event.ID] = event.Result + " by " + event.User
	}
	if results[assignmentID] != "success by "+adminID || results[failure.ID] != "failure by "+targetID {
		t.Fatalf("stream events: %#v", stream)
	}

	var incidents struct {
		Incidents []map[string]interface{} `json:"incidents"`
	}
	decodeBody(t, second(http.MethodGet, "/api/security/incidents", ""), http.StatusOK, &incidents)
	var manual, refused map[string]interface{}
	for _, incident := range incidents.Incidents {
		switch incident["id"] {
		case "manual-incident-" + created.IncidentID:
			manual = incident
		case "audit-incident-" + failure.ID:
			refused = incident
		}
	}
	systems, _ := manual["affectedSystems"].([]interface{})
	if manual["type"] != "intrusion" || len(systems) != 2 || systems[1] != "api" || manual["user"] != adminID {
		t.Fatalf("manual incident: %#v", manual)
	}
	if refused == nil || refused["source_ip"] != "203.0.113.7" {
		t.Fatalf("failed action not listed with its address: %#v", incidents.Incidents)
	}

	var stats struct {
		Total int `json:"total_events"`
	}
	decodeBody(t, second(http.MethodGet, "/api/security/audit/statistics?period=last_7_days", ""), http.StatusOK, &stats)
	if stats.Total != 4 {
		t.Fatalf("statistics total %d, want 4", stats.Total)
	}
	decodeBody(t, second(http.MethodGet, "/api/security/audit/statistics?period=forever", ""), http.StatusBadRequest, nil)

	var exported struct {
		Events []audit.AuditEvent `json:"events"`
		Total  int                `json:"total_events"`
	}
	decodeBody(t, second(http.MethodGet, "/api/security/audit/export", ""), http.StatusOK, &exported)
	oldestFirst := slices.IsSortedFunc(exported.Events, func(a, b audit.AuditEvent) int { return a.Timestamp.Compare(b.Timestamp) })
	if exported.Total != 4 || len(exported.Events) != 4 || !oldestFirst || exported.Events[3].ResourceID != assignmentID {
		t.Fatalf("JSON export: %d events, total %d, oldest first %v", len(exported.Events), exported.Total, oldestFirst)
	}
	rows, err := csv.NewReader(second(http.MethodGet, "/api/security/audit/export?format=csv", "").Body).ReadAll()
	if err != nil || len(rows) != 5 || rows[2][6] != "Seen on node-a,\nthen on the api" {
		t.Fatalf("CSV export: %q, %v", rows, err)
	}

	now := time.Now()
	page, err := audit.NewDatabaseAuditStorage(db).Query(context.Background(), audit.AuditFilter{
		Actors: []string{adminID}, Resources: []string{"user_roles", "security_incident"}, EndTime: &now, Limit: 1, Offset: 1,
	})
	if err != nil || len(page) != 1 || page[0].Resource != "user_roles" {
		t.Fatalf("second page of the admin's events: %#v, %v", page, err)
	}

	if _, err := db.Exec(`DELETE FROM users WHERE id = $1`, adminID); err != nil {
		t.Fatalf("delete actor: %v", err)
	}
	decodeBody(t, second(http.MethodGet, "/api/security/audit/events?user_id="+adminID, ""), http.StatusOK, &trail)
	if len(trail.Events) != 3 {
		t.Fatalf("events of the deleted actor: %#v", trail.Events)
	}
}
