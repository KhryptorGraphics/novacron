package main

import (
	"context"
	"net/http"
	"net/http/httptest"
	"regexp"
	"testing"

	"github.com/DATA-DOG/go-sqlmock"
	"github.com/google/uuid"
	"github.com/gorilla/mux"

	"github.com/khryptorgraphics/novacron/backend/core/auth"
)

func withMaxSessionsPerUser(t *testing.T, n int) {
	t.Helper()
	prev := maxSessionsPerUser
	maxSessionsPerUser = n
	t.Cleanup(func() { maxSessionsPerUser = prev })
}

// createSession hands the configured cap to the insert statement, which
// evicts the oldest live sessions in the same statement.
func TestCreateSessionPassesSessionCap(t *testing.T) {
	withMaxSessionsPerUser(t, 3)
	db, mock, err := sqlmock.New()
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	expectSessionInsert(mock, testUserID, testSessionID)
	if _, _, err := createSession(context.Background(), db, testUserID, "192.0.2.1", "agent"); err != nil {
		t.Fatal(err)
	}
	if err := mock.ExpectationsWereMet(); err != nil {
		t.Fatal(err)
	}
	if !regexp.MustCompile(`(?s)UPDATE sessions SET revoked_at = NOW\(\).*user_id = \$1 AND revoked_at IS NULL.*OFFSET \$6::int - 1`).MatchString(sqlCreateSession) {
		t.Fatal("sqlCreateSession no longer evicts the user's oldest live sessions beyond $6")
	}
}

// Against Postgres with a cap of 2: the third login revokes the first
// session, so its refresh token is refused while the newer two still refresh.
func TestSessionCapRevokesOldestAgainstPostgres(t *testing.T) {
	db := openTestDB(t)
	withMaxSessionsPerUser(t, 2)
	userID := uuid.NewString()
	if _, err := db.Exec(`INSERT INTO users (id, email, username, password_hash, organization_id, status, role) VALUES ($1, 'cap@example.test', 'cap', 'x', $2, 'active', 'viewer')`, userID, defaultOrganizationID); err != nil {
		t.Fatalf("seed user: %v", err)
	}
	ctx := context.Background()
	var tokens []string
	for range 3 {
		_, raw, err := createSession(ctx, db, userID, "192.0.2.9", "agent/1")
		if err != nil {
			t.Fatal(err)
		}
		tokens = append(tokens, raw)
	}
	var live int
	if err := db.QueryRow(`SELECT count(*) FROM sessions WHERE user_id = $1 AND revoked_at IS NULL`, userID).Scan(&live); err != nil || live != 2 {
		t.Fatalf("live sessions = %d (%v), want 2", live, err)
	}

	authManager := auth.NewSimpleAuthManager("test-secret", db)
	router := mux.NewRouter()
	registerAuthSessionRoutes(router, authManager, db, nil, nil)
	refresh := func(raw string) int {
		rec := httptest.NewRecorder()
		router.ServeHTTP(rec, mustJSONRequest(t, http.MethodPost, "/api/auth/refresh", map[string]string{"refreshToken": raw}))
		return rec.Code
	}
	if code := refresh(tokens[0]); code != http.StatusUnauthorized {
		t.Fatalf("evicted session's refresh token: got %d, want 401", code)
	}
	for i, raw := range tokens[1:] {
		if code := refresh(raw); code != http.StatusOK {
			t.Fatalf("session %d refresh: got %d, want 200", i+2, code)
		}
	}
}
