package handlers

import (
	"context"
	"database/sql"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/DATA-DOG/go-sqlmock"
	"github.com/gorilla/mux"
	"github.com/khryptorgraphics/novacron/backend/core/audit"
	"github.com/khryptorgraphics/novacron/backend/core/auth"
	"github.com/pquerna/otp/totp"
	"golang.org/x/crypto/bcrypt"
)

const twoFactorUser = "00000000-0000-0000-0000-0000000002fa"

// twoFactorRouter serves the 2FA routes as the authenticated twoFactorUser in
// session sess-1, the way requireAuth puts them on the context.
func twoFactorRouter(svc *auth.TwoFactorService) http.Handler {
	router := mux.NewRouter()
	router.Use(func(next http.Handler) http.Handler {
		return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			ctx := context.WithValue(r.Context(), "user_id", twoFactorUser)
			ctx = context.WithValue(ctx, "session_id", "sess-1")
			next.ServeHTTP(w, r.WithContext(ctx))
		})
	})
	NewSecurityHandlers(svc, audit.NewSimpleAuditLogger()).RegisterRoutes(router)
	return router
}

func call2FA(t *testing.T, h http.Handler, method, path, body string) (int, map[string]interface{}) {
	t.Helper()
	req := httptest.NewRequest(method, path, strings.NewReader(body))
	req.Header.Set("Content-Type", "application/json")
	w := httptest.NewRecorder()
	h.ServeHTTP(w, req)
	var m map[string]interface{}
	_ = json.Unmarshal(w.Body.Bytes(), &m)
	return w.Code, m
}

// enrolled sets up and enables 2FA for twoFactorUser in memory, with "pw" as
// the account password, and returns the secret, the backup codes and a
// function giving a TOTP code not used yet.
func enrolled(t *testing.T) (*auth.TwoFactorService, string, []string, func() string) {
	t.Helper()
	svc := auth.NewTwoFactorService("NovaCron", []byte("handler-test-key"))
	svc.SetPasswordVerifier(func(_, password string) error {
		if password != "pw" {
			return auth.ErrStepUpFailed
		}
		return nil
	})
	setup, err := svc.SetupTwoFactor(twoFactorUser, "user@example.com")
	if err != nil {
		t.Fatalf("setup: %v", err)
	}
	now := time.Now().UTC()
	code, _ := totp.GenerateCode(setup.Secret, now)
	if err := svc.VerifyAndEnable(twoFactorUser, code); err != nil {
		t.Fatalf("enable: %v", err)
	}
	// The next step's code: unused until a step-up succeeds with it.
	next := func() string {
		c, _ := totp.GenerateCode(setup.Secret, now.Add(30*time.Second))
		return c
	}
	return svc, setup.Secret, setup.BackupCodes, next
}

// TestTwoFactorRoutesNeedStepUp (SecBackend M4): a stolen access token alone
// cannot disable 2FA, replace its secret, mint new backup codes, read the
// stored backup codes or the active secret's QR code.
func TestTwoFactorRoutesNeedStepUp(t *testing.T) {
	svc, _, backup, next := enrolled(t)
	h := twoFactorRouter(svc)

	for _, route := range []struct{ method, path string }{
		{http.MethodPost, "/api/auth/2fa/disable"},
		{http.MethodPost, "/api/auth/2fa/backup-codes"},
	} {
		if code, _ := call2FA(t, h, route.method, route.path, `{}`); code != http.StatusBadRequest {
			t.Fatalf("%s %s with a token only = %d, want 400", route.method, route.path, code)
		}
		if code, _ := call2FA(t, h, route.method, route.path, `{"password":"guess","code":"`+next()+`"}`); code != http.StatusForbidden {
			t.Fatalf("%s %s with a wrong password = %d, want 403", route.method, route.path, code)
		}
	}
	if code, _ := call2FA(t, h, http.MethodPost, "/api/auth/2fa/setup", `{"account_name":"attacker@example.com"}`); code != http.StatusBadRequest {
		t.Fatalf("re-setup over an active secret with a token only = %d, want 400", code)
	}
	if code, _ := call2FA(t, h, http.MethodGet, "/api/auth/2fa/qr", ""); code != http.StatusConflict {
		t.Fatalf("QR of the active secret = %d, want 409", code)
	}
	if !svc.IsEnabled(twoFactorUser) {
		t.Fatal("2FA changed without step-up")
	}

	code, body := call2FA(t, h, http.MethodGet, "/api/auth/2fa/backup-codes", "")
	if code != http.StatusOK || body["backup_codes_remaining"] != float64(auth.BackupCodeCount) {
		t.Fatalf("backup-codes = %d %v, want only the remaining count", code, body)
	}
	if _, leaked := body["backup_codes"]; leaked {
		t.Fatalf("backup-codes returned stored codes: %v", body)
	}

	code, body = call2FA(t, h, http.MethodPost, "/api/auth/2fa/backup-codes",
		`{"password":"pw","code":"`+backup[0]+`","is_backup_code":true}`)
	codes, _ := body["backup_codes"].([]interface{})
	if code != http.StatusOK || len(codes) != auth.BackupCodeCount {
		t.Fatalf("regenerate with step-up = %d %v", code, body)
	}

	code, body = call2FA(t, h, http.MethodPost, "/api/auth/2fa/disable", `{"password":"pw","code":"`+next()+`"}`)
	if code != http.StatusOK || body["success"] != true {
		t.Fatalf("disable with step-up = %d %v", code, body)
	}
	if svc.IsEnabled(twoFactorUser) {
		t.Fatal("2FA still enabled")
	}
}

// TestDisable2FARevokesOtherSessionsOfCaller: the route keeps the caller's
// own session (the session_id requireAuth set) and revokes the rest.
func TestDisable2FARevokesOtherSessionsOfCaller(t *testing.T) {
	db, mock, err := sqlmock.New()
	if err != nil {
		t.Fatalf("sqlmock: %v", err)
	}
	defer db.Close()
	svc := auth.NewTwoFactorService("NovaCron", []byte("handler-test-key"), db)

	mock.ExpectQuery("SELECT secret, enabled").WithArgs(twoFactorUser).WillReturnError(sql.ErrNoRows)
	mock.ExpectExec("INSERT INTO user_two_factor").WillReturnResult(sqlmock.NewResult(0, 1))
	setup, err := svc.SetupTwoFactor(twoFactorUser, "user@example.com")
	if err != nil {
		t.Fatalf("setup: %v", err)
	}
	now := time.Now().UTC()
	code, _ := totp.GenerateCode(setup.Secret, now)
	mock.ExpectExec("UPDATE user_two_factor SET last_step").WillReturnResult(sqlmock.NewResult(0, 1))
	mock.ExpectExec("INSERT INTO user_two_factor").WillReturnResult(sqlmock.NewResult(0, 1))
	if err := svc.VerifyAndEnable(twoFactorUser, code); err != nil {
		t.Fatalf("enable: %v", err)
	}

	hash, _ := bcrypt.GenerateFromPassword([]byte("pw"), bcrypt.MinCost)
	mock.ExpectQuery("SELECT password_hash FROM users").WithArgs(twoFactorUser).
		WillReturnRows(sqlmock.NewRows([]string{"password_hash"}).AddRow(string(hash)))
	mock.ExpectExec("UPDATE user_two_factor SET last_step").WillReturnResult(sqlmock.NewResult(0, 1))
	mock.ExpectBegin()
	mock.ExpectExec("INSERT INTO user_two_factor").WillReturnResult(sqlmock.NewResult(0, 1))
	mock.ExpectExec("UPDATE sessions SET revoked_at").WithArgs(twoFactorUser, "sess-1").
		WillReturnResult(sqlmock.NewResult(0, 2))
	mock.ExpectCommit()

	fresh, _ := totp.GenerateCode(setup.Secret, now.Add(30*time.Second))
	status, body := call2FA(t, twoFactorRouter(svc), http.MethodPost, "/api/auth/2fa/disable", `{"password":"pw","code":"`+fresh+`"}`)
	if status != http.StatusOK || body["revoked_sessions"] != float64(2) {
		t.Fatalf("disable = %d %v, want 200 with 2 revoked sessions", status, body)
	}
	if err := mock.ExpectationsWereMet(); err != nil {
		t.Fatalf("expectations: %v", err)
	}
}
