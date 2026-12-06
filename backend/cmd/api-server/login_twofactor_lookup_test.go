package main

import (
	"database/sql"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"regexp"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/DATA-DOG/go-sqlmock"
	"github.com/gorilla/mux"
	"golang.org/x/crypto/bcrypt"

	"github.com/khryptorgraphics/novacron/backend/core/auth"
)

const sqlTwoFactorLookup = `FROM user_two_factor WHERE user_id = $1`

// A login reads the user's 2FA state once: the login handler needs it to
// decide on the second factor, and the auth response reuses that answer
// instead of querying user_two_factor again. The common case (no 2FA row)
// is not cached by TwoFactorService, so a second read would hit the
// database on every login.
func TestLoginReadsTwoFactorStateOnce(t *testing.T) {
	var twoFactorQueries atomic.Int32
	matcher := sqlmock.QueryMatcherFunc(func(expected, actual string) error {
		if strings.Contains(actual, "user_two_factor") {
			twoFactorQueries.Add(1)
		}
		return sqlmock.QueryMatcherRegexp.Match(expected, actual)
	})
	db, mock, err := sqlmock.New(sqlmock.QueryMatcherOption(matcher))
	if err != nil {
		t.Fatalf("sqlmock: %v", err)
	}
	defer db.Close()

	authManager := auth.NewSimpleAuthManager("test-secret", db)
	twoFactorService := auth.NewTwoFactorService("NovaCron", []byte(authManager.GetJWTSecret()), db)
	router := mux.NewRouter()
	registerPublicRoutes(router, authManager, db, twoFactorService, nil, nil)

	hash, err := bcrypt.GenerateFromPassword([]byte("correct-horse-battery-staple"), bcrypt.MinCost)
	if err != nil {
		t.Fatal(err)
	}
	now := time.Now()
	mock.ExpectQuery(regexp.QuoteMeta(`SELECT username FROM users WHERE email = $1`)).
		WithArgs("user@example.com").
		WillReturnRows(sqlmock.NewRows([]string{"username"}).AddRow("user"))
	mock.ExpectQuery(regexp.QuoteMeta(`FROM users WHERE username = $1`)).
		WithArgs("user").
		WillReturnRows(sqlmock.NewRows([]string{"id", "username", "email", "password_hash", "role", "status", "created_at", "updated_at", "organization_id"}).
			AddRow("7", "user", "user@example.com", string(hash), "admin", "active", now, now, "00000000-0000-0000-0000-000000000001"))
	mock.ExpectQuery(regexp.QuoteMeta(sqlTwoFactorLookup)).WithArgs("7").WillReturnError(sql.ErrNoRows)
	expectSessionInsert(mock, "7", testSessionID)
	// Sentinel: a repeated lookup would be matched (and counted) here.
	mock.ExpectQuery(regexp.QuoteMeta(sqlTwoFactorLookup)).WithArgs("7").WillReturnError(sql.ErrNoRows)

	req := httptest.NewRequest(http.MethodPost, "/api/auth/login", strings.NewReader(`{"email":"user@example.com","password":"correct-horse-battery-staple"}`))
	req.Header.Set("Content-Type", "application/json")
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, req)

	if rec.Code != http.StatusOK {
		t.Fatalf("login: want 200, got %d (%s)", rec.Code, rec.Body.String())
	}
	var payload struct {
		Token string                 `json:"token"`
		User  map[string]interface{} `json:"user"`
	}
	if err := json.NewDecoder(rec.Body).Decode(&payload); err != nil {
		t.Fatal(err)
	}
	if payload.Token == "" {
		t.Fatal("login issued no token")
	}
	if enabled, ok := payload.User["two_factor_enabled"].(bool); !ok || enabled {
		t.Fatalf("user.two_factor_enabled: want false, got %#v", payload.User["two_factor_enabled"])
	}
	if n := twoFactorQueries.Load(); n != 1 {
		t.Fatalf("login queried user_two_factor %d times, want 1", n)
	}
}
