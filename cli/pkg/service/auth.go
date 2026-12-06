package service

import (
	"context"
	"fmt"

	"github.com/novacron/cli/pkg/api"
)

// AuthService talks to the session routes: login (with the two-factor step),
// refresh, logout and the current identity.
type AuthService struct {
	client *api.Client
}

// NewAuthService creates a new auth service
func NewAuthService(client *api.Client) *AuthService {
	return &AuthService{client: client}
}

// Login exchanges credentials for a session. When the account has two-factor
// authentication enabled the answer carries Requires2FA and a TempToken for
// VerifyTwoFactor instead of a session.
func (s *AuthService) Login(ctx context.Context, req api.LoginRequest) (*api.AuthResponse, error) {
	var out api.AuthResponse
	if err := s.client.Post(ctx, "/api/auth/login", req, &out); err != nil {
		return nil, fmt.Errorf("login failed: %w", err)
	}
	if !out.Requires2FA && out.Token == "" {
		return nil, fmt.Errorf("login failed: the server answered without a token")
	}
	return &out, nil
}

// VerifyTwoFactor completes a login that answered Requires2FA.
func (s *AuthService) VerifyTwoFactor(ctx context.Context, req api.TwoFactorLoginRequest) (*api.AuthResponse, error) {
	var out api.AuthResponse
	if err := s.client.Post(ctx, "/api/auth/2fa/verify-login", req, &out); err != nil {
		return nil, fmt.Errorf("two-factor verification failed: %w", err)
	}
	if out.Token == "" {
		return nil, fmt.Errorf("two-factor verification failed: the server answered without a token")
	}
	return &out, nil
}

// Refresh rotates the refresh token and returns a new session. The old
// refresh token stops working: reusing it revokes the session.
func (s *AuthService) Refresh(ctx context.Context, refreshToken string) (*api.AuthResponse, error) {
	var out api.AuthResponse
	if err := s.client.Post(ctx, "/api/auth/refresh", map[string]string{"refreshToken": refreshToken}, &out); err != nil {
		return nil, fmt.Errorf("session refresh failed: %w", err)
	}
	if out.Token == "" {
		return nil, fmt.Errorf("session refresh failed: the server answered without a token")
	}
	return &out, nil
}

// Logout revokes the session the refresh token belongs to.
func (s *AuthService) Logout(ctx context.Context, refreshToken string) error {
	if err := s.client.Post(ctx, "/api/auth/logout", map[string]string{"refreshToken": refreshToken}, nil); err != nil {
		return fmt.Errorf("logout failed: %w", err)
	}
	return nil
}

// Me returns the identity and session of the client's token.
func (s *AuthService) Me(ctx context.Context) (*api.Me, error) {
	var out api.Me
	if err := s.client.Get(ctx, "/api/auth/me", &out); err != nil {
		return nil, fmt.Errorf("failed to read the current session: %w", err)
	}
	return &out, nil
}
