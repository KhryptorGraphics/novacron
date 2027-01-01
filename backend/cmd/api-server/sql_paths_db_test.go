package main

import (
	"context"
	"database/sql"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/google/uuid"
	"github.com/gorilla/mux"

	"github.com/khryptorgraphics/novacron/backend/core/auth"
)

// TestSessionSQLAgainstPostgres runs the session statements (inet cast,
// refresh-token compare-and-swap rotation, revocation by current or previous
// hash, expiry sweep) on a real migrated database: sqlmock never executes SQL.
func TestSessionSQLAgainstPostgres(t *testing.T) {
	db := openTestDB(t)
	ctx := context.Background()
	userID := uuid.NewString()
	if _, err := db.Exec(`INSERT INTO users (id, email, username, password_hash) VALUES ($1, 'sess@example.test', 'sess', 'x')`, userID); err != nil {
		t.Fatalf("seed user: %v", err)
	}
	var sid string
	var created, expires, accessed time.Time
	if err := db.QueryRowContext(ctx, sqlCreateSession, userID, "hash-1", "192.0.2.7", "agent/1", time.Now().Add(time.Hour), 5).
		Scan(&sid, &created, &expires, &accessed); err != nil {
		t.Fatalf("create session: %v", err)
	}
	// An empty IP stays NULL instead of failing the inet cast.
	var sid2 string
	if err := db.QueryRowContext(ctx, sqlCreateSession, userID, "hash-x", "", "", time.Now().Add(time.Hour), 5).
		Scan(&sid2, &created, &expires, &accessed); err != nil {
		t.Fatalf("create session without ip: %v", err)
	}
	if _, err := db.ExecContext(ctx, sqlTouchSessionLastAccessed, sid); err != nil {
		t.Fatalf("touch: %v", err)
	}

	// Rotation: the CAS succeeds once with the current hash and never again.
	var rid, ruser string
	if err := db.QueryRowContext(ctx, sqlRotateRefreshToken, "hash-2", time.Now().Add(2*time.Hour), sid, "hash-1").
		Scan(&rid, &ruser, &created, &expires, &accessed); err != nil || rid != sid || ruser != userID {
		t.Fatalf("rotate: %v (%s %s)", err, rid, ruser)
	}
	err := db.QueryRowContext(ctx, sqlRotateRefreshToken, "hash-3", time.Now().Add(2*time.Hour), sid, "hash-1").
		Scan(&rid, &ruser, &created, &expires, &accessed)
	if !errors.Is(err, sql.ErrNoRows) {
		t.Fatalf("second rotation with the old hash must match no row, got %v", err)
	}
	var isCurrent bool
	var revoked sql.NullTime
	if err := db.QueryRowContext(ctx, sqlLookupSessionByRefreshHash, "hash-1").
		Scan(&rid, &ruser, &created, &revoked, &expires, &isCurrent); err != nil || isCurrent || revoked.Valid {
		t.Fatalf("lookup by previous hash: %v current=%v", err, isCurrent)
	}

	// Reusing the rotated (previous) hash revokes the session.
	res, err := db.ExecContext(ctx, sqlRevokeSessionByRefresh, "hash-1")
	if n, _ := res.RowsAffected(); err != nil || n != 1 {
		t.Fatalf("revoke by previous hash: %v rows=%d", err, n)
	}
	rows, err := db.QueryContext(ctx, sqlListUserSessions, userID)
	if err != nil {
		t.Fatal(err)
	}
	live := 0
	for rows.Next() {
		live++
	}
	rows.Close()
	if live != 1 {
		t.Fatalf("live sessions after revoke = %d, want 1 (the other session)", live)
	}
	if _, err := db.ExecContext(ctx, sqlRevokeSession, sid2); err != nil {
		t.Fatalf("revoke: %v", err)
	}
	if _, err := db.Exec(`UPDATE sessions SET expires_at = NOW() - INTERVAL '1 minute' WHERE id = $1`, sid2); err != nil {
		t.Fatal(err)
	}
	if res, err := db.ExecContext(ctx, sqlSweepExpiredSessions); err != nil {
		t.Fatalf("sweep: %v", err)
	} else if n, _ := res.RowsAffected(); n != 1 {
		t.Fatalf("sweep removed %d rows, want 1", n)
	}
}

// TestSessionListAndRevokeAgainstPostgres drives the session routes on a real
// database: the list carries the sign-in IP and user agent and marks the
// caller's session; another user's session is 404 and stays live; a revoked
// session's access and refresh tokens are refused.
func TestSessionListAndRevokeAgainstPostgres(t *testing.T) {
	db := openTestDB(t)
	ctx := context.Background()
	am := auth.NewSimpleAuthManager(testJWTSecret, db)
	router := mux.NewRouter()
	registerAuthSessionRoutes(router, am, db, nil, nil)

	type signIn struct{ id, access, refresh string }
	account := func(name string) *auth.User {
		t.Helper()
		user, err := createSelfServiceAccount(ctx, db, name, name+"@example.test", strongPassword, registrationProfile{})
		if err != nil {
			t.Fatal(err)
		}
		return user
	}
	login := func(user *auth.User, ip, agent string) signIn {
		t.Helper()
		sess, refresh, err := createSession(ctx, db, user.ID, ip, agent)
		if err != nil {
			t.Fatal(err)
		}
		access, err := issueSessionToken(am.GetJWTSecret(), user, sess.ID)
		if err != nil {
			t.Fatal(err)
		}
		return signIn{sess.ID, access, refresh}
	}
	send := func(req *http.Request, access string, want int) []byte {
		t.Helper()
		if access != "" {
			req.Header.Set("Authorization", "Bearer "+access)
		}
		rec := httptest.NewRecorder()
		router.ServeHTTP(rec, req)
		if rec.Code != want {
			t.Fatalf("%s %s: want %d, got %d (%s)", req.Method, req.URL.Path, want, rec.Code, rec.Body)
		}
		return rec.Body.Bytes()
	}
	list := func(access string) map[string]SessionResponse {
		t.Helper()
		var sessions []SessionResponse
		if err := json.Unmarshal(send(httptest.NewRequest(http.MethodGet, "/api/auth/sessions", nil), access, http.StatusOK), &sessions); err != nil {
			t.Fatal(err)
		}
		byID := make(map[string]SessionResponse, len(sessions))
		for _, s := range sessions {
			byID[s.ID] = s
		}
		return byID
	}
	revoke := func(id, access string, want int) {
		t.Helper()
		send(httptest.NewRequest(http.MethodDelete, "/api/auth/sessions/"+id, nil), access, want)
	}
	refresh := func(token string, want int) {
		t.Helper()
		send(mustJSONRequest(t, http.MethodPost, "/api/auth/refresh", map[string]string{"refreshToken": token}), "", want)
	}

	alice, mallory := account("alice"), account("mallory")
	current := login(alice, "192.0.2.10", "agent/current")
	other := login(alice, "", "agent/other")
	foreign := login(mallory, "2001:db8::7", "agent/mallory")

	got := list(current.access)
	if len(got) != 2 {
		t.Fatalf("alice's sessions: %#v", got)
	}
	if s := got[current.id]; !s.Current || s.IPAddress != "192.0.2.10" || s.UserAgent != "agent/current" {
		t.Fatalf("current session: %#v", s)
	}
	if s := got[other.id]; s.Current || s.IPAddress != "" || s.UserAgent != "agent/other" {
		t.Fatalf("other session: %#v", s)
	}

	// Another user's session: 404, and it keeps working.
	revoke(foreign.id, current.access, http.StatusNotFound)
	if s := list(foreign.access)[foreign.id]; !s.Current || s.IPAddress != "2001:db8::7" {
		t.Fatalf("mallory's session: %#v", s)
	}

	revoke(other.id, current.access, http.StatusOK)
	send(httptest.NewRequest(http.MethodGet, "/api/auth/sessions", nil), other.access, http.StatusUnauthorized)
	refresh(other.refresh, http.StatusUnauthorized)
	revoke(other.id, current.access, http.StatusNotFound)

	third := login(alice, "192.0.2.11", "agent/third")
	var result struct{ Revoked int64 }
	if err := json.Unmarshal(send(httptest.NewRequest(http.MethodPost, "/api/auth/sessions/revoke-others", nil), current.access, http.StatusOK), &result); err != nil || result.Revoked != 1 {
		t.Fatalf("revoke-others: %+v %v", result, err)
	}
	refresh(third.refresh, http.StatusUnauthorized)
	if got := list(current.access); len(got) != 1 || !got[current.id].Current {
		t.Fatalf("after revoke-others: %#v", got)
	}
	refresh(current.refresh, http.StatusOK)
	if got := list(foreign.access); len(got) != 1 {
		t.Fatalf("mallory lost sessions: %#v", got)
	}
}

// TestFabricStateSQLAgainstPostgres covers the peer membership upsert (JSONB
// link profile), its delete, the drain-state upsert and the persisted
// migration job lifecycle on a real migrated database.
func TestFabricStateSQLAgainstPostgres(t *testing.T) {
	db := openTestDB(t)
	ctx := context.Background()

	in := &linkMeasurement{ThroughputBps: 6e7, ProbeBytes: 1 << 20, MeasuredAt: time.Now().UTC().Format(time.RFC3339Nano)}
	if err := upsertClusterPeer(ctx, db, "peer-a", "198.51.100.4:8090", 12.5, in, nil); err != nil {
		t.Fatalf("insert peer: %v", err)
	}
	if err := upsertClusterPeer(ctx, db, "peer-a", "198.51.100.5:8090", 9.0, nil, in); err != nil {
		t.Fatalf("update peer: %v", err)
	}
	var addr string
	var rtt float64
	var inbound, outbound sql.NullFloat64
	if err := db.QueryRow(`SELECT addr, last_rtt_ms, (link->'inbound'->>'throughput_bps')::float8, (link->'outbound'->>'throughput_bps')::float8
		FROM cluster_peers WHERE node_id = 'peer-a'`).Scan(&addr, &rtt, &inbound, &outbound); err != nil {
		t.Fatalf("read peer: %v", err)
	}
	if addr != "198.51.100.5:8090" || rtt != 9.0 || !outbound.Valid || outbound.Float64 != 6e7 {
		t.Fatalf("peer row = %s %v in=%v out=%v", addr, rtt, inbound, outbound)
	}
	if err := deleteClusterPeer(ctx, db, "peer-a"); err != nil {
		t.Fatalf("delete peer: %v", err)
	}

	if err := setNodeDrainState(db, "node-a", nodeDrainDraining); err != nil {
		t.Fatalf("drain upsert: %v", err)
	}
	if err := setNodeDrainState(db, "node-a", nodeDrainDrained); err != nil {
		t.Fatalf("drain update: %v", err)
	}
	if st, err := nodeDrainState(db, "node-a"); err != nil || st != nodeDrainDrained {
		t.Fatalf("drain state = %q, %v", st, err)
	}

	store := newMigrateJobStore(8, db)
	orgID := uuid.NewString()
	if _, err := db.Exec(`INSERT INTO organizations (id, name, slug) VALUES ($1, 'mj-org', 'mj-org')`, orgID); err != nil {
		t.Fatalf("seed org: %v", err)
	}
	jobID := store.create(uuid.NewString(), orgID)
	store.finish(jobID, errors.New("target refused"))
	var status, errText string
	if err := db.QueryRow(`SELECT status, COALESCE(error, '') FROM migration_jobs WHERE id = $1`, jobID).Scan(&status, &errText); err != nil {
		t.Fatalf("read job: %v", err)
	}
	if status != "failed" || errText != "target refused" {
		t.Fatalf("job row = %s %q", status, errText)
	}
}

// TestVMInsertRechecksNetworkTenancyAgainstPostgres: the VM row insert itself
// refuses a network that is neither the VM organization's nor shared, so a
// network made private between the create's check and its insert cannot end
// up carrying another organization's VM; an own or shared network inserts.
func TestVMInsertRechecksNetworkTenancyAgainstPostgres(t *testing.T) {
	db := openTestDB(t)
	ctx := context.Background()
	orgA, orgB := uuid.NewString(), uuid.NewString()
	for _, o := range []string{orgA, orgB} {
		if _, err := db.Exec(`INSERT INTO organizations (id, name, slug) VALUES ($1, $2, $2)`, o, "org-"+o[:8]); err != nil {
			t.Fatalf("seed org: %v", err)
		}
	}
	netB := uuid.NewString()
	if _, err := db.Exec(`INSERT INTO networks (id, name, bridge, cidr, organization_id, shared) VALUES ($1, 'b-net', 'ncbr-0a1b2c3d4e', '10.77.0.0/24', $2, false)`, netB, orgB); err != nil {
		t.Fatalf("seed network: %v", err)
	}
	insert := func(org, network string) (int64, error) {
		res, err := db.ExecContext(ctx, sqlInsertVMRow, uuid.NewString(), "vm", "stopped", 1, 256, 1, nil, "node-a", "", "", org, []byte(`{}`), network)
		if err != nil {
			return 0, err
		}
		return res.RowsAffected()
	}
	if n, err := insert(orgA, netB); err != nil || n != 0 {
		t.Fatalf("org A on org B's private network: rows=%d err=%v, want 0 rows", n, err)
	}
	if n, err := insert(orgB, netB); err != nil || n != 1 {
		t.Fatalf("org B on its own network: rows=%d err=%v, want 1", n, err)
	}
	if _, err := db.Exec(`UPDATE networks SET shared = true WHERE id = $1`, netB); err != nil {
		t.Fatal(err)
	}
	if n, err := insert(orgA, netB); err != nil || n != 1 {
		t.Fatalf("org A on a shared network: rows=%d err=%v, want 1", n, err)
	}
	if n, err := insert(orgA, ""); err != nil || n != 1 {
		t.Fatalf("no network: rows=%d err=%v, want 1", n, err)
	}
}

// TestFabricWriteSQLAgainstPostgres runs the fabric job, work-unit, dispatched
// job, drain and source-row statements on a real migrated database.
func TestFabricWriteSQLAgainstPostgres(t *testing.T) {
	db := openTestDB(t)
	ctx := context.Background()
	org := uuid.NewString()
	if _, err := db.Exec(`INSERT INTO organizations (id, name, slug) VALUES ($1, 'fw-org', 'fw-org')`, org); err != nil {
		t.Fatalf("seed org: %v", err)
	}
	jobID, vmID := uuid.NewString(), uuid.NewString()
	if _, err := db.ExecContext(ctx, sqlInsertFabricJob, jobID, vmID, "node-a", "/bin/true", "", jobStatusRunning, "cost", org); err != nil {
		t.Fatalf("insert job: %v", err)
	}
	if _, err := db.ExecContext(ctx, sqlSetFabricJobStatus, jobStatusCompleted, jobID); err != nil {
		t.Fatalf("set status: %v", err)
	}
	dispatched := uuid.NewString()
	for i := 0; i < 2; i++ { // a repeated dispatch is a no-op
		if _, err := db.ExecContext(ctx, sqlRecordDispatchedJob, dispatched, vmID, "node-b", "/bin/sleep", jobStatusRunning, "dispatched", ""); err != nil {
			t.Fatalf("dispatched insert %d: %v", i, err)
		}
	}
	res, err := db.ExecContext(ctx, sqlCancelFabricJobsByVM, jobStatusCancelled, vmID, jobStatusCancelled)
	if n, _ := res.RowsAffected(); err != nil || n != 2 {
		t.Fatalf("cancel by vm: rows=%d err=%v, want 2", n, err)
	}
	var name sql.NullString
	var status string
	if err := db.QueryRow(`SELECT name, status FROM fabric_jobs WHERE id = $1`, jobID).Scan(&name, &status); err != nil || name.Valid || status != jobStatusCancelled {
		t.Fatalf("job row = %v %q %v", name, status, err)
	}

	unitID := uuid.NewString()
	if _, err := db.ExecContext(ctx, sqlInsertWorkUnit, unitID, uuid.NewString(), "node-a", "/bin/true", "unit", jobStatusRunning, "locality",
		org, []byte(`["`+strings.Repeat("a", 64)+`"]`), int64(4096), 1, 3, "", "none"); err != nil {
		t.Fatalf("insert work unit: %v", err)
	}
	var workUnit bool
	var hashes string
	if err := db.QueryRow(`SELECT work_unit, artifact_hashes::text FROM fabric_jobs WHERE id = $1`, unitID).Scan(&workUnit, &hashes); err != nil || !workUnit || !strings.Contains(hashes, "aaaa") {
		t.Fatalf("work unit row = %v %q %v", workUnit, hashes, err)
	}

	vms := map[string]string{}
	for _, label := range []string{"admin", "org", "none"} {
		id := uuid.NewString()
		vms[label] = id
		o := ""
		if label == "org" {
			o = org
		}
		if _, err := db.ExecContext(ctx, sqlInsertVMRow, id, label, "running", 1, 256, 1, nil, "node-a", "", "", o, []byte(`{}`), ""); err != nil {
			t.Fatalf("seed vm: %v", err)
		}
	}
	if _, err := db.Exec(sqlMarkVMMigrating, vms["admin"]); err != nil {
		t.Fatalf("mark migrating: %v", err)
	}
	for label, run := range map[string]func() (sql.Result, error){
		"admin": func() (sql.Result, error) { return db.ExecContext(ctx, sqlRetireSourceVMAdmin, vms["admin"]) },
		"org":   func() (sql.Result, error) { return db.ExecContext(ctx, sqlRetireSourceVMInOrg, vms["org"], org) },
		"none":  func() (sql.Result, error) { return db.ExecContext(ctx, sqlRetireSourceVMNoOrg, vms["none"]) },
	} {
		res, err := run()
		if n, _ := res.RowsAffected(); err != nil || n != 1 {
			t.Fatalf("retire %s: rows=%d err=%v", label, n, err)
		}
	}
}
