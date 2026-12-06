package main

import (
	"bytes"
	"database/sql"
	"errors"
	"net/http"
	"net/http/httptest"
	"regexp"
	"strings"
	"testing"
	"time"

	"github.com/DATA-DOG/go-sqlmock"
	"github.com/golang-jwt/jwt/v5"
	"github.com/gorilla/mux"
	"golang.org/x/crypto/bcrypt"

	"github.com/khryptorgraphics/novacron/backend/core/auth"
)

func signClaims(t *testing.T, method jwt.SigningMethod, claims jwt.MapClaims, key interface{}) string {
	t.Helper()
	s, err := jwt.NewWithClaims(method, claims).SignedString(key)
	if err != nil {
		t.Fatal(err)
	}
	return s
}

// TestValidateJWTPinsHS256AndRequiresExp: only HS256 tokens with an unexpired
// exp claim verify; HS384/HS512 with the same secret, "none", a missing exp
// and an expired exp are all refused.
func TestValidateJWTPinsHS256AndRequiresExp(t *testing.T) {
	secret := []byte(testJWTSecret)
	future := time.Now().Add(time.Hour).Unix()
	cases := []struct {
		name  string
		token string
		ok    bool
	}{
		{"HS256 with exp", signClaims(t, jwt.SigningMethodHS256, jwt.MapClaims{"user_id": "u", "exp": future}, secret), true},
		{"HS256 without exp", signClaims(t, jwt.SigningMethodHS256, jwt.MapClaims{"user_id": "u"}, secret), false},
		{"HS256 expired", signClaims(t, jwt.SigningMethodHS256, jwt.MapClaims{"user_id": "u", "exp": time.Now().Add(-time.Minute).Unix()}, secret), false},
		{"HS384", signClaims(t, jwt.SigningMethodHS384, jwt.MapClaims{"user_id": "u", "exp": future}, secret), false},
		{"HS512", signClaims(t, jwt.SigningMethodHS512, jwt.MapClaims{"user_id": "u", "exp": future}, secret), false},
		{"none", signClaims(t, jwt.SigningMethodNone, jwt.MapClaims{"user_id": "u", "exp": future}, jwt.UnsafeAllowNoneSignatureType), false},
		{"wrong secret", signClaims(t, jwt.SigningMethodHS256, jwt.MapClaims{"user_id": "u", "exp": future}, []byte("other")), false},
	}
	for _, tc := range cases {
		_, err := validateJWT(tc.token, testJWTSecret)
		if (err == nil) != tc.ok {
			t.Fatalf("%s: err=%v, want ok=%v", tc.name, err, tc.ok)
		}
	}
}

// TestTwoFactorRequiredDistinguishesMissingFromFailed: no user_two_factor
// row means no second factor; a failed lookup is an error, not "disabled".
func TestTwoFactorRequiredDistinguishesMissingFromFailed(t *testing.T) {
	db, mock, err := sqlmock.New()
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	svc := auth.NewTwoFactorService("NovaCron", []byte(testJWTSecret), db)

	mock.ExpectQuery(`FROM user_two_factor`).WithArgs("u-none").WillReturnError(sql.ErrNoRows)
	if on, err := twoFactorRequired(svc, "u-none"); on || err != nil {
		t.Fatalf("no 2FA row: on=%v err=%v, want false,nil", on, err)
	}
	mock.ExpectQuery(`FROM user_two_factor`).WithArgs("u-fail").WillReturnError(errors.New("driver: bad connection"))
	if _, err := twoFactorRequired(svc, "u-fail"); err == nil {
		t.Fatal("a failed 2FA lookup was reported as 2FA disabled")
	}
	if userHasEnabledTwoFactor(svc, "") {
		t.Fatal("empty user id")
	}
}

// TestLoginFailsClosedWhen2FALookupFails: correct password, but the 2FA state
// cannot be read: login answers 503 and issues no token.
func TestLoginFailsClosedWhen2FALookupFails(t *testing.T) {
	db, mock, err := sqlmock.New()
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	mock.MatchExpectationsInOrder(false)
	am := auth.NewSimpleAuthManager(testJWTSecret, db)
	svc := auth.NewTwoFactorService("NovaCron", []byte(testJWTSecret), db)
	router := mux.NewRouter()
	registerPublicRoutes(router, am, db, svc, nil, nil)

	hash, _ := bcrypt.GenerateFromPassword([]byte("Correct-Horse-9"), bcrypt.MinCost)
	now := time.Now().UTC()
	mock.ExpectQuery(`FROM users WHERE username = \$1`).WithArgs("carol").
		WillReturnRows(sqlmock.NewRows([]string{"id", "username", "email", "password_hash", "role", "status", "created_at", "updated_at", "organization_id"}).
			AddRow("u-carol", "carol", "carol@example.com", string(hash), "admin", "active", now, now, defaultOrganizationID))
	mock.ExpectQuery(`FROM user_two_factor`).WithArgs("u-carol").WillReturnError(errors.New("driver: bad connection"))

	req := mustJSONRequest(t, http.MethodPost, "/api/auth/login", map[string]string{"username": "carol", "password": "Correct-Horse-9"})
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, req)
	if rec.Code != http.StatusServiceUnavailable {
		t.Fatalf("login with failed 2FA lookup: %d %s", rec.Code, rec.Body)
	}
	body := rec.Body.String()
	if strings.Contains(body, "token") || strings.Contains(body, "eyJ") {
		t.Fatalf("login issued a credential while failing closed: %s", body)
	}
}

// TestCheckEmailAndRegisterGating: with registration off, check-email is 404
// and register 403 without touching the database; with it on, both sit behind
// the per-IP signup limiter (NOVACRON_LOGIN_RATE_LIMIT).
func TestCheckEmailAndRegisterGating(t *testing.T) {
	t.Setenv("NOVACRON_LOGIN_RATE_LIMIT", "2")
	db, mock, err := sqlmock.New()
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	mock.MatchExpectationsInOrder(false)
	router := mux.NewRouter()
	registerPublicRoutes(router, auth.NewSimpleAuthManager(testJWTSecret, db), db, nil, nil, nil)
	do := func(method, path, body string) *httptest.ResponseRecorder {
		req := httptest.NewRequest(method, path, bytes.NewReader([]byte(body)))
		req.RemoteAddr = "192.0.2.77:5000"
		rec := httptest.NewRecorder()
		router.ServeHTTP(rec, req)
		return rec
	}

	setRegistration(t, false)
	for range 5 {
		if rec := do(http.MethodGet, "/api/auth/check-email?email=a@example.com", ""); rec.Code != http.StatusNotFound {
			t.Fatalf("check-email with registration off: %d", rec.Code)
		}
		if rec := do(http.MethodPost, "/auth/register", `{}`); rec.Code != http.StatusForbidden {
			t.Fatalf("register with registration off: %d", rec.Code)
		}
	}
	if err := mock.ExpectationsWereMet(); err != nil {
		t.Fatal(err)
	}

	setRegistration(t, true)
	mock.ExpectQuery(regexp.QuoteMeta(`SELECT EXISTS(SELECT 1 FROM users WHERE email = $1)`)).
		WillReturnRows(sqlmock.NewRows([]string{"exists"}).AddRow(true))
	if rec := do(http.MethodGet, "/api/auth/check-email?email=a@example.com", ""); rec.Code != http.StatusOK {
		t.Fatalf("check-email with registration on: %d %s", rec.Code, rec.Body)
	}
	if rec := do(http.MethodPost, "/api/auth/register", `{"email":"x@example.com","password":"weak"}`); rec.Code != http.StatusBadRequest {
		t.Fatalf("register (2nd attempt in window): %d", rec.Code)
	}
	rec := do(http.MethodPost, "/api/auth/register", `{"email":"x@example.com","password":"weak"}`)
	if rec.Code != http.StatusTooManyRequests || rec.Header().Get("Retry-After") == "" {
		t.Fatalf("3rd signup attempt from one IP: %d, want 429 with Retry-After", rec.Code)
	}
}

// TestInternalAuthFailureLimiter: refused node-RPC credentials from one IP
// lead to 429 after the limit, before the handler runs; another IP and
// accepted traffic are unaffected, and the block lifts after the window.
func TestInternalAuthFailureLimiter(t *testing.T) {
	cfg := hardenedConfig()
	cfg.RateLimit.InternalAuthFailures = 3
	cfg.RateLimit.InternalAuthFailureWindow = time.Minute
	calls := 0
	h := layeredRouter(cfg, func(r *mux.Router) {
		r.HandleFunc("/internal/thing", func(w http.ResponseWriter, r *http.Request) {
			calls++
			if r.Header.Get("X-Migration-Secret") != "right" {
				writeJSONError(w, http.StatusForbidden, "forbidden")
				return
			}
			writeJSON(w, http.StatusOK, map[string]string{"ok": "1"})
		})
	})
	do := func(ip, secret string) int {
		req := httptest.NewRequest(http.MethodPost, "/internal/thing", nil)
		req.RemoteAddr = ip + ":7000"
		req.Header.Set("X-Migration-Secret", secret)
		rec := httptest.NewRecorder()
		h.ServeHTTP(rec, req)
		return rec.Code
	}
	for range 20 {
		if code := do("192.0.2.5", "right"); code != http.StatusOK {
			t.Fatalf("accepted peer traffic throttled: %d", code)
		}
	}
	for i := range 3 {
		if code := do("198.51.100.9", "guess"); code != http.StatusForbidden {
			t.Fatalf("guess %d: %d, want 403", i+1, code)
		}
	}
	before := calls
	if code := do("198.51.100.9", "right"); code != http.StatusTooManyRequests {
		t.Fatalf("after 3 failures: %d, want 429", code)
	}
	if calls != before {
		t.Fatal("a blocked request reached the handler")
	}
	if code := do("192.0.2.5", "right"); code != http.StatusOK {
		t.Fatalf("other peer blocked: %d", code)
	}

	l := newInternalAuthFailureLimiter(1, time.Minute, nil)
	now := time.Unix(100, 0)
	l.now = func() time.Time { return now }
	l.recordFailure("ip")
	if blocked, wait := l.blocked("ip"); !blocked || wait != time.Minute {
		t.Fatalf("blocked=%v wait=%s", blocked, wait)
	}
	now = now.Add(61 * time.Second)
	if blocked, _ := l.blocked("ip"); blocked {
		t.Fatal("block did not lift after the window")
	}
	if newInternalAuthFailureLimiter(0, time.Minute, nil) != nil {
		t.Fatal("limit 0 must disable")
	}
}

// TestLoginDatabaseFailureIs503: a database failure during the username
// lookup is not "invalid credentials".
func TestLoginDatabaseFailureIs503(t *testing.T) {
	db, mock, err := sqlmock.New()
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	router := mux.NewRouter()
	registerPublicRoutes(router, auth.NewSimpleAuthManager(testJWTSecret, db), db, nil, nil, nil)
	mock.ExpectQuery(regexp.QuoteMeta(`SELECT username FROM users WHERE email = $1`)).WillReturnError(errors.New("dial tcp: connection refused"))
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, mustJSONRequest(t, http.MethodPost, "/api/auth/login", map[string]string{"email": "a@example.com", "password": "x"}))
	if rec.Code != http.StatusServiceUnavailable {
		t.Fatalf("db down: %d %s", rec.Code, rec.Body)
	}
	mock.ExpectQuery(regexp.QuoteMeta(`SELECT username FROM users WHERE email = $1`)).WillReturnError(sql.ErrNoRows)
	rec = httptest.NewRecorder()
	router.ServeHTTP(rec, mustJSONRequest(t, http.MethodPost, "/api/auth/login", map[string]string{"email": "nobody@example.com", "password": "x"}))
	if rec.Code != http.StatusUnauthorized {
		t.Fatalf("unknown email: %d %s", rec.Code, rec.Body)
	}
}
