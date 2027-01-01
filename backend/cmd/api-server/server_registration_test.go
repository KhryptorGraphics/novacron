package main

import (
	"bytes"
	"context"
	"database/sql"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"os"
	"regexp"
	"strings"
	"testing"

	"github.com/DATA-DOG/go-sqlmock"
	"github.com/gorilla/mux"
	"github.com/lib/pq"

	"github.com/khryptorgraphics/novacron/backend/core/auth"
	core_vm "github.com/khryptorgraphics/novacron/backend/core/vm"
	"github.com/khryptorgraphics/novacron/backend/pkg/config"
)

func setRegistration(t *testing.T, on bool) {
	t.Helper()
	old := selfRegistration.Load()
	selfRegistration.Store(on)
	t.Cleanup(func() { selfRegistration.Store(old) })
}

func postRegister(t *testing.T, db *sql.DB, body map[string]string) *httptest.ResponseRecorder {
	t.Helper()
	router := mux.NewRouter()
	registerPublicRoutes(router, auth.NewSimpleAuthManager(testJWTSecret, db), db, nil, nil, nil)
	b, _ := json.Marshal(body)
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, "/api/auth/register", bytes.NewReader(b)))
	return rec
}

const strongPassword = "Str0ng!Passw0rd"

func TestRegistrationDisabledByDefault(t *testing.T) {
	setRegistration(t, false)
	db, mock, err := sqlmock.New()
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	rec := postRegister(t, db, map[string]string{"email": "a@example.com", "password": strongPassword})
	if rec.Code != http.StatusForbidden || decodeLifecycleBody(t, rec)["error"] != "registration is disabled" {
		t.Fatalf("disabled registration: %d %s", rec.Code, rec.Body)
	}
	if err := mock.ExpectationsWereMet(); err != nil {
		t.Fatal(err)
	}
}

func TestRegistrationRejectsWeakPassword(t *testing.T) {
	setRegistration(t, true)
	db, mock, err := sqlmock.New()
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	for _, pw := range []string{"short1!", "alllowercase1!", "NoDigitsHere!", "NoSymbols123"} {
		rec := postRegister(t, db, map[string]string{"email": "a@example.com", "password": pw})
		if rec.Code != http.StatusBadRequest {
			t.Fatalf("weak password %q: %d %s", pw, rec.Code, rec.Body)
		}
	}
	if err := mock.ExpectationsWereMet(); err != nil {
		t.Fatalf("a weak password reached the database: %v", err)
	}
}

// TestRegistrationCreatesOwnOrganizationAsViewer: the account and a new
// organization are inserted in one transaction; the account is a viewer in
// that organization (never the shared default one), whatever tenant the
// request names.
func TestRegistrationCreatesOwnOrganizationAsViewer(t *testing.T) {
	setRegistration(t, true)
	db, mock, err := sqlmock.New()
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	const orgID = "7d1c3b0e-0000-4000-8000-00000000abcd"
	mock.ExpectBegin()
	mock.ExpectQuery(regexp.QuoteMeta(sqlInsertSelfServiceOrg)).
		WithArgs("alice", sqlmock.AnyArg()).
		WillReturnRows(sqlmock.NewRows([]string{"id"}).AddRow(orgID))
	mock.ExpectQuery(regexp.QuoteMeta(sqlInsertSelfServiceUser)).
		WithArgs("alice", "alice@example.com", sqlmock.AnyArg(), "viewer", orgID, "", "", "").
		WillReturnRows(sqlmock.NewRows([]string{"id"}).AddRow("u-1"))
	mock.ExpectCommit()

	rec := postRegister(t, db, map[string]string{"username": "alice", "email": "alice@example.com", "password": strongPassword, "tenant_id": defaultOrganizationID})
	out := decodeLifecycleBody(t, rec)
	if rec.Code != http.StatusCreated || out["role"] != "viewer" || out["organization_id"] != orgID {
		t.Fatalf("registration: %d %s", rec.Code, rec.Body)
	}
	if err := mock.ExpectationsWereMet(); err != nil {
		t.Fatal(err)
	}
}

// TestRegistrationPersistsProfile: the name, phone and organization name the
// form sends are stored trimmed and returned, and the new organization takes
// that name.
func TestRegistrationPersistsProfile(t *testing.T) {
	setRegistration(t, true)
	db, mock, err := sqlmock.New()
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	mock.ExpectBegin()
	mock.ExpectQuery(regexp.QuoteMeta(sqlInsertSelfServiceOrg)).
		WithArgs("Acme Corp", sqlmock.AnyArg()).
		WillReturnRows(sqlmock.NewRows([]string{"id"}).AddRow("o-1"))
	mock.ExpectQuery(regexp.QuoteMeta(sqlInsertSelfServiceUser)).
		WithArgs("alice", "alice@example.com", sqlmock.AnyArg(), "viewer", "o-1", "Alice", "Smith", "+1 555 123 4567").
		WillReturnRows(sqlmock.NewRows([]string{"id"}).AddRow("u-1"))
	mock.ExpectCommit()

	rec := postRegister(t, db, map[string]string{
		"email": "alice@example.com", "password": strongPassword,
		"firstName": " Alice ", "lastName": "Smith", "phone": " +1 555 123 4567 ", "organizationName": "  Acme Corp ",
	})
	out := decodeLifecycleBody(t, rec)
	if rec.Code != http.StatusCreated || out["firstName"] != "Alice" || out["lastName"] != "Smith" ||
		out["phone"] != "+1 555 123 4567" || out["organizationName"] != "Acme Corp" {
		t.Fatalf("registration: %d %s", rec.Code, rec.Body)
	}
	if err := mock.ExpectationsWereMet(); err != nil {
		t.Fatal(err)
	}
}

// TestRegistrationRejectsUnstorableProfile: values the columns cannot hold are
// refused with the field named, before the database (never truncated, never a
// 500).
func TestRegistrationRejectsUnstorableProfile(t *testing.T) {
	setRegistration(t, true)
	db, mock, err := sqlmock.New()
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	for field, value := range map[string]string{
		"firstName":        strings.Repeat("é", 101),
		"lastName":         "Smi\x00th",
		"phone":            strings.Repeat("1", 21),
		"organizationName": strings.Repeat("o", 101),
	} {
		rec := postRegister(t, db, map[string]string{"email": "a@example.com", "password": strongPassword, field: value})
		if rec.Code != http.StatusBadRequest || !strings.Contains(rec.Body.String(), field) {
			t.Fatalf("%s: %d %s", field, rec.Code, rec.Body)
		}
	}
	if err := mock.ExpectationsWereMet(); err != nil {
		t.Fatalf("an invalid profile reached the database: %v", err)
	}
}

func TestRegistrationDuplicateIs409(t *testing.T) {
	setRegistration(t, true)
	db, mock, err := sqlmock.New()
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	mock.ExpectBegin()
	mock.ExpectQuery(regexp.QuoteMeta(sqlInsertSelfServiceOrg)).WillReturnRows(sqlmock.NewRows([]string{"id"}).AddRow("o-1"))
	mock.ExpectQuery(regexp.QuoteMeta(sqlInsertSelfServiceUser)).WillReturnError(&pq.Error{Code: "23505", Constraint: "users_email_key"})
	mock.ExpectRollback()
	rec := postRegister(t, db, map[string]string{"email": "alice@example.com", "password": strongPassword})
	if rec.Code != http.StatusConflict || bytes.Contains(rec.Body.Bytes(), []byte("users_email_key")) {
		t.Fatalf("duplicate: %d %s", rec.Code, rec.Body)
	}
	if err := mock.ExpectationsWereMet(); err != nil {
		t.Fatalf("the organization insert was not rolled back: %v", err)
	}
}

func TestSelfServiceOrgSlug(t *testing.T) {
	a, err := selfServiceOrgSlug("Alice Smith!!")
	if err != nil {
		t.Fatal(err)
	}
	b, _ := selfServiceOrgSlug("Alice Smith!!")
	if !regexp.MustCompile(`^alice-smith-[0-9a-f]{8}$`).MatchString(a) || a == b {
		t.Fatalf("slugs %q %q", a, b)
	}
	if s, _ := selfServiceOrgSlug("!!!"); !regexp.MustCompile(`^org-[0-9a-f]{8}$`).MatchString(s) {
		t.Fatalf("empty base slug %q", s)
	}
}

// TestVMMutationsRequireOperator: viewer, readonly and user accounts get 403
// on every VM-changing route before any database lookup; operator and admin
// pass the gate (they reach the organization check, here a 404 because the
// mock database has no VM).
func TestVMMutationsRequireOperator(t *testing.T) {
	routes := []struct{ method, path string }{
		{http.MethodPost, "/api/vms"},
		{http.MethodDelete, "/api/vms/vm-1"},
		{http.MethodPost, "/api/vms/vm-1/start"},
		{http.MethodPost, "/api/vms/vm-1/stop"},
		{http.MethodPost, "/api/vms/vm-1/pause"},
		{http.MethodPost, "/api/vms/vm-1/resume"},
		{http.MethodPost, "/api/vms/vm-1/restart"},
		{http.MethodPost, "/api/vms/vm-1/interfaces"},
		{http.MethodPut, "/api/vms/vm-1/interfaces/if-1"},
		{http.MethodDelete, "/api/vms/vm-1/interfaces/if-1"},
	}
	am := auth.NewSimpleAuthManager(testJWTSecret, nil)
	for _, role := range []string{"viewer", "readonly", "user", "operator", "admin"} {
		db, mock, err := sqlmock.New()
		if err != nil {
			t.Fatal(err)
		}
		mock.MatchExpectationsInOrder(false)
		router := mux.NewRouter()
		api := router.PathPrefix("/api").Subrouter()
		api.Use(requireAuth(am, nil))
		registerSecureAPIRoutes(api, db, nil, t.TempDir())
		for _, rt := range routes {
			req := httptest.NewRequest(rt.method, rt.path, bytes.NewReader([]byte(`{}`)))
			req.Header.Set("Authorization", signedBearerToken(t, am, "u-"+role, "org-x", role))
			rec := httptest.NewRecorder()
			router.ServeHTTP(rec, req)
			denied := rec.Code == http.StatusForbidden
			if want := role == "viewer" || role == "readonly" || role == "user"; denied != want {
				t.Fatalf("%s %s as %s: %d %s (denied=%v, want %v)", rt.method, rt.path, role, rec.Code, rec.Body, denied, want)
			}
		}
		db.Close()
	}
}

func writePasswordFile(t *testing.T, password string) string {
	t.Helper()
	p := t.TempDir() + "/admin.password"
	if err := os.WriteFile(p, []byte(password+"\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	return p
}

// TestBootstrapAdmin: creates the first admin only while none exists, refuses
// a weak password file before touching the database, and reports a clash with
// an existing non-admin account by variable name.
func TestBootstrapAdmin(t *testing.T) {
	db, mock, err := sqlmock.New()
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	cfg := config.AuthConfig{BootstrapAdminEmail: "root@example.com", BootstrapAdminPasswordFile: writePasswordFile(t, strongPassword)}

	if created, err := bootstrapAdmin(context.Background(), db, config.AuthConfig{}); created || err != nil {
		t.Fatalf("unconfigured: %v %v", created, err)
	}

	mock.ExpectQuery(regexp.QuoteMeta(sqlInsertBootstrapAdmin)).
		WithArgs("root", "root@example.com", sqlmock.AnyArg(), defaultOrganizationID).
		WillReturnRows(sqlmock.NewRows([]string{"id"}).AddRow("u-admin"))
	if created, err := bootstrapAdmin(context.Background(), db, cfg); !created || err != nil {
		t.Fatalf("first boot: created=%v err=%v", created, err)
	}

	mock.ExpectQuery(regexp.QuoteMeta(sqlInsertBootstrapAdmin)).WillReturnRows(sqlmock.NewRows([]string{"id"}))
	if created, err := bootstrapAdmin(context.Background(), db, cfg); created || err != nil {
		t.Fatalf("admin exists: created=%v err=%v", created, err)
	}

	mock.ExpectQuery(regexp.QuoteMeta(sqlInsertBootstrapAdmin)).WillReturnError(&pq.Error{Code: "23505"})
	if _, err := bootstrapAdmin(context.Background(), db, cfg); err == nil || !strings.Contains(err.Error(), "NOVACRON_BOOTSTRAP_ADMIN_EMAIL") {
		t.Fatalf("clash: %v", err)
	}

	weak := cfg
	weak.BootstrapAdminPasswordFile = writePasswordFile(t, "password")
	if _, err := bootstrapAdmin(context.Background(), db, weak); err == nil || !strings.Contains(err.Error(), "NOVACRON_BOOTSTRAP_ADMIN_PASSWORD_FILE") || strings.Contains(err.Error(), "password\"") {
		t.Fatalf("weak password file: %v", err)
	}
	missing := cfg
	missing.BootstrapAdminPasswordFile = "/nonexistent/admin.password"
	if _, err := bootstrapAdmin(context.Background(), db, missing); err == nil || !strings.Contains(err.Error(), "NOVACRON_BOOTSTRAP_ADMIN_PASSWORD_FILE") {
		t.Fatalf("missing file: %v", err)
	}
	if err := mock.ExpectationsWereMet(); err != nil {
		t.Fatal(err)
	}
}

func testBootstrapConfig(t *testing.T) config.AuthConfig {
	t.Helper()
	return config.AuthConfig{BootstrapAdminEmail: "root@example.com", BootstrapAdminPasswordFile: writePasswordFile(t, strongPassword)}
}

// TestPowerActionStateConflictIs409: an action the VM's state does not allow
// (pause a stopped VM, resume a running one) is the caller's conflict, never
// a 500; the rule table matches core/vm.
func TestPowerActionStateConflictIs409(t *testing.T) {
	cases := []struct {
		action string
		state  core_vm.State
		ok     bool
	}{
		{"pause", core_vm.StateStopped, false}, {"pause", core_vm.StateRunning, true},
		{"resume", core_vm.StateRunning, false}, {"resume", core_vm.StatePaused, true},
		{"start", core_vm.StatePaused, false}, {"start", core_vm.StateStopped, true}, {"start", core_vm.StateRunning, true},
		{"stop", core_vm.StatePaused, false}, {"stop", core_vm.StateRunning, true}, {"stop", core_vm.StateStopped, true},
		{"restart", core_vm.StatePaused, false}, {"restart", core_vm.StateFailed, true},
	}
	for _, tc := range cases {
		if got := vmActionAllowed(tc.action, tc.state); got != tc.ok {
			t.Fatalf("vmActionAllowed(%s, %s) = %v, want %v", tc.action, tc.state, got, tc.ok)
		}
	}
	if got := vmActionStatus(errors.New("failed to pause VM: VM v1 is in state stopped, cannot pause")); got != http.StatusConflict {
		t.Fatalf("core state refusal mapped to %d, want 409", got)
	}
	if got := vmActionStatus(errors.New("qmp: connection reset")); got != http.StatusInternalServerError {
		t.Fatalf("driver failure mapped to %d, want 500", got)
	}
}

func TestTwoFactorEncryptionKeySelection(t *testing.T) {
	am := auth.NewSimpleAuthManager(testJWTSecret, nil)
	cfg := &config.Config{}
	if got := string(twoFactorEncryptionKey(cfg, am)); got != testJWTSecret {
		t.Fatalf("fallback key %q, want the JWT secret", got)
	}
	cfg.Auth.TwoFactorEncryptionKey = strings.Repeat("k", 32)
	if got := string(twoFactorEncryptionKey(cfg, am)); got != cfg.Auth.TwoFactorEncryptionKey {
		t.Fatalf("configured key not used: %q", got)
	}
}
