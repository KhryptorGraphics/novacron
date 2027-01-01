package auth

import (
	"crypto/rand"
	"database/sql"
	"errors"
	"fmt"
	"strings"
	"sync"
	"time"

	"github.com/golang-jwt/jwt/v5"
	"golang.org/x/crypto/bcrypt"
)

// SimpleAuthManager provides basic authentication functionality and implements AuthManager interface
type SimpleAuthManager struct {
	db        *sql.DB
	jwtSecret string
}

// NewSimpleAuthManager creates a new simple auth manager
func NewSimpleAuthManager(jwtSecret string, db *sql.DB) *SimpleAuthManager {
	return &SimpleAuthManager{
		db:        db,
		jwtSecret: jwtSecret,
	}
}

// GetJWTSecret returns the JWT secret for middleware
func (m *SimpleAuthManager) GetJWTSecret() string {
	return m.jwtSecret
}

// ErrAuthUnavailable means the credentials could not be checked (the user
// lookup failed for a reason other than "no such user"); the login handler
// answers 503 rather than reporting bad credentials.
var ErrAuthUnavailable = errors.New("authentication temporarily unavailable")

// errUserNotFound is scanUser's answer for a missing user row.
var errUserNotFound = errors.New("user not found")

// compareHashAndPassword is bcrypt's comparison; a variable so tests can
// observe that every login attempt pays for exactly one comparison.
var compareHashAndPassword = bcrypt.CompareHashAndPassword

// dummyPasswordHash is compared against when the username is unknown, so an
// unknown username costs the same bcrypt work as a known one and login time
// does not reveal which usernames exist. The hashed password is random bytes
// generated once per process: no password can match it, and there is no
// literal to leak.
var dummyPasswordHash = sync.OnceValue(func() []byte {
	password := make([]byte, 32)
	if _, err := rand.Read(password); err != nil {
		panic(fmt.Sprintf("generate dummy password: %v", err))
	}
	hash, err := bcrypt.GenerateFromPassword(password, bcrypt.DefaultCost)
	if err != nil {
		panic(fmt.Sprintf("generate dummy bcrypt hash: %v", err))
	}
	return hash
})

// Authenticate validates username/password and returns user and JWT token
func (m *SimpleAuthManager) Authenticate(username, password string) (*User, string, error) {
	// Get user from database
	user, err := m.getUserByUsername(username)
	if err != nil {
		if !errors.Is(err, errUserNotFound) {
			return nil, "", fmt.Errorf("%w: %v", ErrAuthUnavailable, err)
		}
		_ = compareHashAndPassword(dummyPasswordHash(), []byte(password))
		return nil, "", errors.New("invalid credentials")
	}

	// Verify the password before looking at the status, so an inactive
	// account takes as long as any other.
	passwordErr := compareHashAndPassword([]byte(user.PasswordHash), []byte(password))

	// Only active users may authenticate; all other schema statuses are non-login states.
	if user.Status != UserStatusActive || passwordErr != nil {
		return nil, "", errors.New("invalid credentials")
	}
	// Generate JWT token
	token, err := m.generateJWTToken(user)
	if err != nil {
		return nil, "", fmt.Errorf("failed to generate token: %w", err)
	}

	return user, token, nil
}

// CreateUser creates a new user.
// tenantID is accepted for caller compatibility but is NOT persisted: the
// canonical users table (database/migrations/000001_init_schema.up.sql) has no
// tenancy column. Role is mapped onto the built-in admin, operator or viewer.
func (m *SimpleAuthManager) CreateUser(username, email, password, role, tenantID string) (*User, error) {
	// Hash password
	passwordHash, err := bcrypt.GenerateFromPassword([]byte(password), bcrypt.DefaultCost)
	if err != nil {
		return nil, fmt.Errorf("failed to hash password: %w", err)
	}

	role, ok := canonicalUserRole(role)
	if !ok {
		return nil, fmt.Errorf("invalid role: %s (valid: admin, operator, viewer; aliases: super-admin, user, readonly)", role)
	}

	// Insert user into database. organization_id: the seeded "default" org is
	// the attribution base for all self-registered users (see migration 000010).
	var userID string
	err = m.db.QueryRow(`
		INSERT INTO users (username, email, password_hash, role, status, organization_id)
		VALUES ($1, $2, $3, $4, 'active', '00000000-0000-0000-0000-000000000001')
		RETURNING id
	`, username, email, string(passwordHash), role).Scan(&userID)

	if err != nil {
		return nil, fmt.Errorf("failed to create user: %w", err)
	}

	// Return the created user
	return &User{
		ID:           userID,
		Username:     username,
		Email:        email,
		PasswordHash: string(passwordHash),
		RoleIDs:      []string{role},
		Status:       UserStatusActive,
		CreatedAt:    time.Now(),
		UpdatedAt:    time.Now(),
		Roles: []*Role{
			{
				ID:   role,
				Name: role,
			},
		},
	}, nil
}

// canonicalUserRole maps incoming role labels onto the built-in roles 'admin',
// 'operator' and 'viewer'; anything unrecognized is rejected
// (ok=false) instead of silently collapsing to 'viewer'.
func canonicalUserRole(role string) (string, bool) {
	switch strings.ToLower(strings.TrimSpace(role)) {
	case "admin", "super-admin":
		return "admin", true
	case "operator":
		return "operator", true
	case "viewer", "user", "readonly":
		return "viewer", true
	default:
		return "", false
	}
}

// selectUser reads the columns scanUser scans. The organization name comes
// from a primary-key subquery, so a lookup stays one statement and one row.
const selectUser = `
	SELECT id, username, email, password_hash, role, status, created_at, updated_at, organization_id,
	       first_name, last_name, phone,
	       (SELECT name FROM organizations WHERE organizations.id = users.organization_id)
	FROM users `

// GetUser gets a user by ID
func (m *SimpleAuthManager) GetUser(userID string) (*User, error) {
	return m.scanUser(m.db.QueryRow(selectUser+`WHERE id = $1`, userID))
}

// getUserByUsername gets a user by username
func (m *SimpleAuthManager) getUserByUsername(username string) (*User, error) {
	return m.scanUser(m.db.QueryRow(selectUser+`WHERE username = $1`, username))
}

// scanUser builds a User from a canonical users row: uuid id, role (a
// roles.id), user_status enum, organization_id (nullable). Tenancy
// is the seeded default org until org management APIs move users out.
func (m *SimpleAuthManager) scanUser(row *sql.Row) (*User, error) {
	var user User
	var role, status string
	var createdAt, updatedAt time.Time
	var orgID, firstName, lastName, phone, orgName sql.NullString

	err := row.Scan(
		&user.ID,
		&user.Username,
		&user.Email,
		&user.PasswordHash,
		&role,
		&status,
		&createdAt,
		&updatedAt,
		&orgID,
		&firstName,
		&lastName,
		&phone,
		&orgName,
	)

	if err != nil {
		if err == sql.ErrNoRows {
			return nil, errUserNotFound
		}
		return nil, fmt.Errorf("failed to get user: %w", err)
	}

	user.FirstName = firstName.String
	user.LastName = lastName.String
	user.Phone = phone.String
	user.OrganizationName = orgName.String
	user.CreatedAt = createdAt
	user.UpdatedAt = updatedAt
	user.Status = UserStatus(status)
	user.RoleIDs = []string{role}
	// organization_id comes back as NULL only in pre-migration edge cases;
	// default to the shared org so we never emit an empty tenant_id claim.
	user.TenantID = orgID.String
	if !orgID.Valid || user.TenantID == "" {
		user.TenantID = "00000000-0000-0000-0000-000000000001"
	}

	// Load user roles (simplified - just use the role field for now)
	user.Roles = []*Role{
		{
			ID:   role,
			Name: role,
		},
	}

	return &user, nil
}

// generateJWTToken generates a JWT token for a user
func (m *SimpleAuthManager) generateJWTToken(user *User) (string, error) {
	// Get the primary role name for JWT claims
	roleName := "user" // Default role
	if len(user.Roles) > 0 {
		roleName = user.Roles[0].Name
	}

	// Create the claims
	claims := jwt.MapClaims{
		"user_id":   user.ID,
		"username":  user.Username,
		"email":     user.Email,
		"role":      roleName,
		"tenant_id": user.TenantID,
		"exp":       time.Now().Add(24 * time.Hour).Unix(), // Expires in 24 hours
		"iat":       time.Now().Unix(),                     // Issued at
	}

	// Create the token
	token := jwt.NewWithClaims(jwt.SigningMethodHS256, claims)

	// Sign the token
	tokenString, err := token.SignedString([]byte(m.jwtSecret))
	if err != nil {
		return "", fmt.Errorf("failed to sign token: %w", err)
	}

	return tokenString, nil
}
