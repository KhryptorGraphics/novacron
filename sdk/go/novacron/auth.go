package novacron

import (
	"context"
	"errors"
	"fmt"
	"net/http"
	"strings"
	"time"
)

// User is the identity carried by the login, refresh and me answers.
type User struct {
	ID               string   `json:"id"`
	Email            string   `json:"email"`
	Role             string   `json:"role"`
	Roles            []string `json:"roles"`
	TenantID         string   `json:"tenant_id"`
	Status           string   `json:"status"`
	TwoFactorEnabled bool     `json:"two_factor_enabled"`
}

// Session is one login: the access token, the refresh token that renews it,
// and when the access token expires.
type Session struct {
	Token        string `json:"token"`
	RefreshToken string `json:"refreshToken"`
	ExpiresAt    string `json:"expiresAt"`
	User         User   `json:"user"`
}

// SessionInfo is the server-side session of GET /api/auth/me.
type SessionInfo struct {
	ID        string `json:"id"`
	ExpiresAt string `json:"expiresAt"`
}

// Me is the answer of GET /api/auth/me.
type Me struct {
	User    User         `json:"user"`
	Session *SessionInfo `json:"session,omitempty"`
}

// TwoFactorRequiredError is returned by Login for accounts with two-factor
// authentication; pass TempToken and the user's code to VerifyTwoFactor.
type TwoFactorRequiredError struct {
	TempToken string
}

func (e *TwoFactorRequiredError) Error() string {
	return "novacron: two-factor code required (call VerifyTwoFactor)"
}

// ErrNoRefreshToken is returned by Refresh before a login.
var ErrNoRefreshToken = errors.New("novacron: no refresh token: log in first")

type authAnswer struct {
	Session
	Requires2FA bool   `json:"requires_2fa"`
	TempToken   string `json:"temp_token"`
}

// Login exchanges an email or username and a password for a session, which
// the client then uses for every request.
func (c *Client) Login(ctx context.Context, user, password string) (*Session, error) {
	body := map[string]string{"password": password}
	if strings.Contains(user, "@") {
		body["email"] = user
	} else {
		body["username"] = user
	}
	var out authAnswer
	if _, err := c.do(ctx, http.MethodPost, "/api/auth/login", nil, body, &out, nil); err != nil {
		return nil, err
	}
	if out.Requires2FA {
		return nil, &TwoFactorRequiredError{TempToken: out.TempToken}
	}
	return c.adopt(&out.Session)
}

// VerifyTwoFactor completes a login that returned *TwoFactorRequiredError.
// Set backupCode when code is one of the account's backup codes.
func (c *Client) VerifyTwoFactor(ctx context.Context, tempToken, code string, backupCode bool) (*Session, error) {
	body := map[string]interface{}{"temp_token": tempToken, "code": code, "is_backup_code": backupCode}
	var out Session
	if _, err := c.do(ctx, http.MethodPost, "/api/auth/2fa/verify-login", nil, body, &out, nil); err != nil {
		return nil, err
	}
	return c.adopt(&out)
}

// Refresh renews the session with its refresh token. The server rotates the
// refresh token: the client keeps the new one, and the old one stops working
// (reusing it revokes the session).
func (c *Client) Refresh(ctx context.Context) (*Session, error) {
	c.mu.RLock()
	refresh := c.refreshToken
	c.mu.RUnlock()
	if refresh == "" {
		return nil, ErrNoRefreshToken
	}
	var out Session
	if _, err := c.do(ctx, http.MethodPost, "/api/auth/refresh", nil, map[string]string{"refreshToken": refresh}, &out, nil); err != nil {
		return nil, err
	}
	return c.adopt(&out)
}

// Logout revokes the session on the server and forgets its tokens.
func (c *Client) Logout(ctx context.Context) error {
	c.mu.RLock()
	refresh := c.refreshToken
	c.mu.RUnlock()
	if refresh != "" {
		if _, err := c.do(ctx, http.MethodPost, "/api/auth/logout", nil, map[string]string{"refreshToken": refresh}, nil, nil); err != nil {
			return err
		}
	}
	c.mu.Lock()
	c.token, c.refreshToken, c.expiresAt = "", "", time.Time{}
	c.mu.Unlock()
	return nil
}

// Me returns the identity and session of the current token.
func (c *Client) Me(ctx context.Context) (*Me, error) {
	var out Me
	if _, err := c.do(ctx, http.MethodGet, "/api/auth/me", nil, nil, &out, nil); err != nil {
		return nil, err
	}
	return &out, nil
}

// TokenExpiresAt returns when the current access token expires (zero when
// unknown).
func (c *Client) TokenExpiresAt() time.Time {
	c.mu.RLock()
	defer c.mu.RUnlock()
	return c.expiresAt
}

func (c *Client) adopt(s *Session) (*Session, error) {
	if s.Token == "" {
		return nil, fmt.Errorf("novacron: the server answered without a token")
	}
	expires, _ := time.Parse(time.RFC3339, s.ExpiresAt)
	c.mu.Lock()
	c.token, c.refreshToken, c.expiresAt = s.Token, s.RefreshToken, expires
	c.mu.Unlock()
	return s, nil
}
