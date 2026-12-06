// Package auth stores the CLI's sessions: one access token and refresh token
// per configured cluster, written by `novacron login` to
// ~/.novacron/tokens.json (mode 0600).
package auth

import (
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"time"

	"github.com/mitchellh/go-homedir"
)

// expirySkew refreshes a session slightly before the server would reject it.
const expirySkew = 30 * time.Second

// Session is the stored login of one cluster.
type Session struct {
	Token        string    `json:"token"`
	RefreshToken string    `json:"refreshToken,omitempty"`
	ExpiresAt    time.Time `json:"expiresAt"`
	Email        string    `json:"email,omitempty"`
}

// Expired reports whether the access token is past (or within a few seconds
// of) its expiry. A zero ExpiresAt is treated as not expiring.
func (s *Session) Expired(now time.Time) bool {
	return !s.ExpiresAt.IsZero() && now.Add(expirySkew).After(s.ExpiresAt)
}

// ErrNoSession is returned by Load when the cluster has no stored session.
var ErrNoSession = errors.New("no stored session")

// TokenStore manages stored sessions.
type TokenStore struct {
	path string
}

// NewTokenStore returns the store at ~/.novacron/tokens.json.
func NewTokenStore() (*TokenStore, error) {
	home, err := homedir.Dir()
	if err != nil {
		return nil, err
	}
	return NewTokenStoreAt(filepath.Join(home, ".novacron", "tokens.json")), nil
}

// NewTokenStoreAt returns a store backed by the given file.
func NewTokenStoreAt(path string) *TokenStore {
	return &TokenStore{path: path}
}

// Save stores the session of a cluster, replacing any previous one.
func (s *TokenStore) Save(cluster string, session *Session) error {
	sessions, err := s.loadAll()
	if err != nil {
		return err
	}
	sessions[cluster] = session
	return s.saveAll(sessions)
}

// Load returns the session of a cluster, or ErrNoSession.
func (s *TokenStore) Load(cluster string) (*Session, error) {
	sessions, err := s.loadAll()
	if err != nil {
		return nil, err
	}
	session, ok := sessions[cluster]
	if !ok || session == nil || session.Token == "" {
		return nil, fmt.Errorf("%w for cluster %q", ErrNoSession, cluster)
	}
	return session, nil
}

// Delete removes the session of a cluster; a missing one is not an error.
func (s *TokenStore) Delete(cluster string) error {
	sessions, err := s.loadAll()
	if err != nil {
		return err
	}
	if _, ok := sessions[cluster]; !ok {
		return nil
	}
	delete(sessions, cluster)
	return s.saveAll(sessions)
}

func (s *TokenStore) loadAll() (map[string]*Session, error) {
	data, err := os.ReadFile(s.path)
	if err != nil {
		if os.IsNotExist(err) {
			return make(map[string]*Session), nil
		}
		return nil, err
	}

	sessions := make(map[string]*Session)
	if err := json.Unmarshal(data, &sessions); err != nil {
		return nil, fmt.Errorf("%s is not valid JSON: %w", s.path, err)
	}
	return sessions, nil
}

func (s *TokenStore) saveAll(sessions map[string]*Session) error {
	if err := os.MkdirAll(filepath.Dir(s.path), 0700); err != nil {
		return err
	}
	data, err := json.MarshalIndent(sessions, "", "  ")
	if err != nil {
		return err
	}

	// Write a sibling file and rename it over the old one so a crash never
	// leaves a truncated store behind.
	tmp := s.path + ".tmp"
	if err := os.WriteFile(tmp, data, 0600); err != nil {
		return err
	}
	return os.Rename(tmp, s.path)
}
