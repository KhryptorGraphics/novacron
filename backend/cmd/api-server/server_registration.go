//go:build !novacron_enhanced && !novacron_improved && !novacron_multicloud && !novacron_production && !novacron_real_backend && !novacron_secure && !novacron_working && !novacron_simple_api

package main

import (
	"context"
	"crypto/rand"
	"database/sql"
	"encoding/hex"
	"errors"
	"fmt"
	"os"
	"regexp"
	"strings"
	"sync/atomic"
	"time"
	"unicode"
	"unicode/utf8"

	"github.com/lib/pq"
	"golang.org/x/crypto/bcrypt"

	"github.com/khryptorgraphics/novacron/backend/core/auth"
	"github.com/khryptorgraphics/novacron/backend/pkg/config"
	"github.com/khryptorgraphics/novacron/backend/pkg/logger"
)

// Self-service registration (POST /auth/register and its /api alias).
//
// It is off unless NOVACRON_ALLOW_REGISTRATION is set: an open signup that
// lands in a shared organization hands every anonymous caller that
// organization's data. When on, each account is created together with a new
// organization of its own and the viewer role, so it can read only its own
// (empty) organization and change nothing until an admin promotes it.

// selfRegistration mirrors cfg.Auth.AllowRegistration; buildCanonicalRouter
// sets it before the routes serve.
var selfRegistration atomic.Bool

// selfServiceRole is the role of a self-registered account (roles.name).
const selfServiceRole = "viewer"

const sqlInsertSelfServiceOrg = `INSERT INTO organizations (name, slug) VALUES ($1, $2) RETURNING id`

const sqlInsertSelfServiceUser = `
	INSERT INTO users (username, email, password_hash, role, status, organization_id, first_name, last_name, phone)
	VALUES ($1, $2, $3, $4, 'active', $5, NULLIF($6, ''), NULLIF($7, ''), NULLIF($8, ''))
	RETURNING id`

// registrationProfile is the optional personal data of a self-registration.
type registrationProfile struct {
	FirstName        string `json:"firstName"`
	LastName         string `json:"lastName"`
	Phone            string `json:"phone"`
	OrganizationName string `json:"organizationName"`
}

// normalize trims every field and refuses what cannot be stored: longer than
// the column (users.first_name/last_name VARCHAR(100), users.phone
// VARCHAR(20); organization names are capped at 100) or holding control
// characters (PostgreSQL text cannot store NUL).
func (p *registrationProfile) normalize() error {
	for _, field := range []struct {
		name  string
		value *string
		max   int
	}{
		{"firstName", &p.FirstName, 100},
		{"lastName", &p.LastName, 100},
		{"phone", &p.Phone, 20},
		{"organizationName", &p.OrganizationName, 100},
	} {
		*field.value = strings.TrimSpace(*field.value)
		if utf8.RuneCountInString(*field.value) > field.max {
			return fmt.Errorf("%s must be at most %d characters", field.name, field.max)
		}
		if strings.ContainsFunc(*field.value, unicode.IsControl) {
			return fmt.Errorf("%s must not contain control characters", field.name)
		}
	}
	return nil
}

// errAccountExists reports a username or email that is already taken. The
// message names neither, so the route cannot confirm which accounts exist.
var errAccountExists = errors.New("account could not be created")

// errUsernameTaken reports a username another account already has.
var errUsernameTaken = errors.New("username is taken")

// usernameAttempts bounds the names tried for a derived username.
const usernameAttempts = 5

var slugUnsafe = regexp.MustCompile(`[^a-z0-9]+`)

// selfServiceOrgSlug derives a unique organization slug from the
// organization's name: a lower-case readable prefix plus a random suffix
// (slug is UNIQUE).
func selfServiceOrgSlug(name string) (string, error) {
	base := strings.Trim(slugUnsafe.ReplaceAllString(strings.ToLower(name), "-"), "-")
	if len(base) > 40 {
		base = base[:40]
	}
	if base == "" {
		base = "org"
	}
	var suffix [4]byte
	if _, err := rand.Read(suffix[:]); err != nil {
		return "", err
	}
	return base + "-" + hex.EncodeToString(suffix[:]), nil
}

// createSelfServiceAccount creates the account and its organization. A taken
// email, or a taken given username, is errAccountExists. An empty username is
// derived from the email's local part, with a random suffix while that name is
// taken. profile must be normalized.
func createSelfServiceAccount(ctx context.Context, db *sql.DB, username, email, password string, profile registrationProfile) (*auth.User, error) {
	hash, err := bcrypt.GenerateFromPassword([]byte(password), bcrypt.DefaultCost)
	if err != nil {
		return nil, fmt.Errorf("hash password: %w", err)
	}
	derived := username == ""
	if derived {
		username = defaultUsernameFromEmail(email)
		// users.username is VARCHAR(100): leave room for the suffix.
		if r := []rune(username); len(r) > 93 {
			username = string(r[:93])
		}
	}
	base := username
	for attempt := 1; ; attempt++ {
		user, err := insertSelfServiceAccount(ctx, db, username, email, string(hash), profile)
		if !errors.Is(err, errUsernameTaken) {
			return user, err
		}
		if !derived || attempt == usernameAttempts {
			return nil, errAccountExists
		}
		var suffix [3]byte
		if _, err := rand.Read(suffix[:]); err != nil {
			return nil, fmt.Errorf("username suffix: %w", err)
		}
		username = base + "-" + hex.EncodeToString(suffix[:])
	}
}

// insertSelfServiceAccount inserts a new organization and the account in one
// transaction, so an account never exists outside its own organization. The
// organization is named profile.OrganizationName, or the username without one.
func insertSelfServiceAccount(ctx context.Context, db *sql.DB, username, email, passwordHash string, profile registrationProfile) (*auth.User, error) {
	orgName := profile.OrganizationName
	if orgName == "" {
		orgName = username
	}
	slug, err := selfServiceOrgSlug(orgName)
	if err != nil {
		return nil, fmt.Errorf("organization slug: %w", err)
	}

	tx, err := db.BeginTx(ctx, nil)
	if err != nil {
		return nil, fmt.Errorf("begin: %w", err)
	}
	defer tx.Rollback() // no-op after Commit

	var orgID string
	if err := tx.QueryRowContext(ctx, sqlInsertSelfServiceOrg, orgName, slug).Scan(&orgID); err != nil {
		return nil, fmt.Errorf("create organization: %w", err)
	}
	var userID string
	if err := tx.QueryRowContext(ctx, sqlInsertSelfServiceUser, username, email, passwordHash, selfServiceRole, orgID,
		profile.FirstName, profile.LastName, profile.Phone).Scan(&userID); err != nil {
		var pqErr *pq.Error
		if errors.As(err, &pqErr) && pqErr.Code == "23505" { // unique_violation
			if pqErr.Constraint == "users_username_key" {
				return nil, errUsernameTaken
			}
			return nil, errAccountExists
		}
		return nil, fmt.Errorf("create user: %w", err)
	}
	if err := tx.Commit(); err != nil {
		return nil, fmt.Errorf("commit: %w", err)
	}

	now := time.Now()
	return &auth.User{
		ID:               userID,
		Username:         username,
		Email:            email,
		PasswordHash:     passwordHash,
		FirstName:        profile.FirstName,
		LastName:         profile.LastName,
		Phone:            profile.Phone,
		OrganizationName: orgName,
		TenantID:         orgID,
		RoleIDs:          []string{selfServiceRole},
		Roles:            []*auth.Role{{ID: selfServiceRole, Name: selfServiceRole}},
		Status:           auth.UserStatusActive,
		CreatedAt:        now,
		UpdatedAt:        now,
	}, nil
}

// First-admin bootstrap. A fresh install (migrations only, no seeds) has no
// account, and self-registration never creates an admin, so the first admin
// comes from NOVACRON_BOOTSTRAP_ADMIN_EMAIL + _PASSWORD_FILE at startup.

// sqlInsertBootstrapAdmin creates the admin only while no admin exists, in one
// statement, so a restart (or the variables left set) never adds a second one.
const sqlInsertBootstrapAdmin = `
	INSERT INTO users (username, email, password_hash, role, status, email_verified, organization_id)
	SELECT $1, $2, $3, 'admin', 'active', TRUE, $4
	WHERE NOT EXISTS (SELECT 1 FROM users WHERE role = 'admin')
	RETURNING id`

// readBootstrapPassword reads the first line of the password file and checks
// it against the admin password policy. Errors name the variable, never the
// password.
func readBootstrapPassword(path string) (string, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return "", fmt.Errorf("NOVACRON_BOOTSTRAP_ADMIN_PASSWORD_FILE: %w", err)
	}
	password := strings.TrimSpace(strings.SplitN(string(raw), "\n", 2)[0])
	if err := validateCanonicalPassword(password); err != nil {
		return "", fmt.Errorf("NOVACRON_BOOTSTRAP_ADMIN_PASSWORD_FILE: %w", err)
	}
	return password, nil
}

// bootstrapAdmin creates the configured first admin in the default
// organization when no admin exists yet. created=false with a nil error means
// an admin already existed (or bootstrap is not configured).
func bootstrapAdmin(ctx context.Context, db *sql.DB, c config.AuthConfig) (created bool, err error) {
	if c.BootstrapAdminEmail == "" {
		return false, nil
	}
	password, err := readBootstrapPassword(c.BootstrapAdminPasswordFile)
	if err != nil {
		return false, err
	}
	username := c.BootstrapAdminUsername
	if username == "" {
		username = defaultUsernameFromEmail(c.BootstrapAdminEmail)
	}
	hash, err := bcrypt.GenerateFromPassword([]byte(password), bcrypt.DefaultCost)
	if err != nil {
		return false, fmt.Errorf("hash bootstrap admin password: %w", err)
	}
	var id string
	err = db.QueryRowContext(ctx, sqlInsertBootstrapAdmin, username, c.BootstrapAdminEmail, string(hash), defaultOrganizationID).Scan(&id)
	switch {
	case errors.Is(err, sql.ErrNoRows):
		return false, nil
	case pgErrorCode(err) == "23505":
		return false, fmt.Errorf("NOVACRON_BOOTSTRAP_ADMIN_EMAIL: a non-admin account already uses this email or username %q; promote it instead", username)
	case err != nil:
		return false, fmt.Errorf("create bootstrap admin: %w", err)
	}
	return true, nil
}

// twoFactorEncryptionKey is the key the TOTP secrets are encrypted with:
// NOVACRON_2FA_ENCRYPTION_KEY when set (required with ENVIRONMENT=production,
// config.Validate). Otherwise it falls back to the JWT secret with one
// warning, which ties every stored 2FA secret to AUTH_SECRET: rotating that
// secret then breaks every 2FA login.
func twoFactorEncryptionKey(cfg *config.Config, authManager *auth.SimpleAuthManager) []byte {
	if k := cfg.Auth.TwoFactorEncryptionKey; k != "" {
		return []byte(k)
	}
	logger.Warn("NOVACRON_2FA_ENCRYPTION_KEY is not set: 2FA secrets are encrypted with a key derived from AUTH_SECRET, so rotating AUTH_SECRET will break every 2FA login; set a separate key (openssl rand -hex 32)")
	return []byte(authManager.GetJWTSecret())
}
