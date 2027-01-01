package auth

import (
	"database/sql"
	"errors"
	"testing"
	"time"

	"github.com/DATA-DOG/go-sqlmock"
	"golang.org/x/crypto/bcrypt"
)

// TestAuthenticateComparesPasswordForEveryUsername (SecBackend L1): login
// pays for one bcrypt comparison whether the username is unknown, the
// account inactive or the password wrong, so its timing does not reveal
// which usernames exist.
func TestAuthenticateComparesPasswordForEveryUsername(t *testing.T) {
	calls := 0
	prev := compareHashAndPassword
	compareHashAndPassword = func(hash, password []byte) error {
		calls++
		return prev(hash, password)
	}
	t.Cleanup(func() { compareHashAndPassword = prev })

	db, mock, err := sqlmock.New()
	if err != nil {
		t.Fatalf("sqlmock: %v", err)
	}
	defer db.Close()
	manager := NewSimpleAuthManager("test-secret", db)
	hash, _ := bcrypt.GenerateFromPassword([]byte("right"), bcrypt.MinCost)
	userRow := func(status string) *sqlmock.Rows {
		return sqlmock.NewRows([]string{"id", "username", "email", "password_hash", "role", "status", "created_at", "updated_at", "organization_id", "first_name", "last_name", "phone", "name"}).
			AddRow("00000000-0000-0000-0000-000000000001", "alice", "a@example.com", string(hash), "viewer", status, time.Now(), time.Now(), nil, nil, nil, nil, nil)
	}

	cases := []struct {
		name     string
		prepare  func()
		password string
	}{
		{"unknown username", func() {
			mock.ExpectQuery("FROM users WHERE username").WithArgs("ghost").WillReturnError(sql.ErrNoRows)
		}, "right"},
		{"inactive account", func() {
			mock.ExpectQuery("FROM users WHERE username").WithArgs("ghost").WillReturnRows(userRow("inactive"))
		}, "right"},
		{"wrong password", func() {
			mock.ExpectQuery("FROM users WHERE username").WithArgs("ghost").WillReturnRows(userRow("active"))
		}, "wrong"},
	}
	for _, c := range cases {
		calls = 0
		c.prepare()
		if _, _, err := manager.Authenticate("ghost", c.password); err == nil {
			t.Fatalf("%s: authenticated", c.name)
		}
		if calls != 1 {
			t.Fatalf("%s: %d bcrypt comparisons, want 1", c.name, calls)
		}
	}
	if err := mock.ExpectationsWereMet(); err != nil {
		t.Fatalf("expectations: %v", err)
	}
}

// TestAuthenticateReportsLookupFailureAsUnavailable: a database failure while
// loading the user is ErrAuthUnavailable (the handler answers 503), not
// "invalid credentials".
func TestAuthenticateReportsLookupFailureAsUnavailable(t *testing.T) {
	db, mock, err := sqlmock.New()
	if err != nil {
		t.Fatalf("sqlmock: %v", err)
	}
	defer db.Close()
	mock.ExpectQuery("FROM users WHERE username").WithArgs("alice").WillReturnError(errors.New("connection refused"))
	if _, _, err := NewSimpleAuthManager("s", db).Authenticate("alice", "pw"); !errors.Is(err, ErrAuthUnavailable) {
		t.Fatalf("err = %v, want ErrAuthUnavailable", err)
	}
	mock.ExpectQuery("FROM users WHERE username").WithArgs("ghost").WillReturnError(sql.ErrNoRows)
	if _, _, err := NewSimpleAuthManager("s", db).Authenticate("ghost", "pw"); err == nil || errors.Is(err, ErrAuthUnavailable) {
		t.Fatalf("unknown user err = %v, want invalid credentials", err)
	}
}
