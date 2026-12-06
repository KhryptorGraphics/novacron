package commands

import (
	"context"
	"errors"
	"fmt"
	"path/filepath"
	"time"

	"github.com/novacron/cli/pkg/api"
	"github.com/novacron/cli/pkg/auth"
	"github.com/novacron/cli/pkg/config"
	"github.com/novacron/cli/pkg/service"
)

// refreshTimeout bounds the silent session refresh run before a command.
const refreshTimeout = 15 * time.Second

// configManager loads the CLI configuration from --config, or the default
// ~/.novacron/config.yaml.
func configManager() (*config.Manager, error) {
	return config.NewManager(cfgFile)
}

// tokenStore returns the session store kept next to the configuration file,
// so --config selects both.
func tokenStore(cfg *config.Manager) *auth.TokenStore {
	return auth.NewTokenStoreAt(filepath.Join(filepath.Dir(cfg.Path()), "tokens.json"))
}

// targetCluster returns the cluster named by --cluster, or the current one.
func targetCluster(cfg *config.Manager) (*config.Cluster, error) {
	if clusterName != "" {
		return cfg.Cluster(clusterName)
	}
	cluster, err := cfg.GetCurrentCluster()
	if errors.Is(err, config.ErrNoCurrentCluster) {
		return nil, fmt.Errorf("no cluster configured: run `novacron config set-cluster <name> --server <url>` then `novacron login`")
	}
	return cluster, err
}

// newClusterClient builds an unauthenticated client for a cluster; the
// global --insecure flag adds to the cluster's own setting.
func newClusterClient(cluster *config.Cluster) (*api.Client, error) {
	return api.NewClient(cluster.Server, api.WithInsecure(cluster.Insecure || insecure))
}

// clusterAPIClient builds an authenticated API client for the target cluster.
// An expired access token is renewed with the stored refresh token first and
// the rotated session is saved; the server revokes a session whose old
// refresh token is reused, so the new one must replace it on disk.
func clusterAPIClient() (*api.Client, error) {
	cfg, err := configManager()
	if err != nil {
		return nil, err
	}
	cluster, err := targetCluster(cfg)
	if err != nil {
		return nil, err
	}
	client, err := newClusterClient(cluster)
	if err != nil {
		return nil, err
	}

	store := tokenStore(cfg)
	session, err := store.Load(cluster.Name)
	if err != nil {
		if errors.Is(err, auth.ErrNoSession) {
			return nil, fmt.Errorf("not logged in to cluster %q: run `novacron login`", cluster.Name)
		}
		return nil, err
	}

	if session.Expired(time.Now()) {
		if session.RefreshToken == "" {
			return nil, fmt.Errorf("session for cluster %q expired: run `novacron login`", cluster.Name)
		}
		ctx, cancel := context.WithTimeout(context.Background(), refreshTimeout)
		defer cancel()
		resp, err := service.NewAuthService(client).Refresh(ctx, session.RefreshToken)
		if err != nil {
			return nil, fmt.Errorf("session for cluster %q expired and could not be renewed (%v): run `novacron login`", cluster.Name, err)
		}
		session = sessionFromAuth(resp, session.Email)
		if err := store.Save(cluster.Name, session); err != nil {
			return nil, fmt.Errorf("failed to save the renewed session: %w", err)
		}
	}

	client.SetToken(session.Token)
	return client, nil
}

// sessionFromAuth converts a login or refresh answer into a stored session.
// An unparsable expiry is stored as zero (never refreshed proactively); the
// server still rejects the token once it lapses.
func sessionFromAuth(resp *api.AuthResponse, fallbackEmail string) *auth.Session {
	expires, _ := time.Parse(time.RFC3339, resp.ExpiresAt)
	email := resp.User.Email
	if email == "" {
		email = fallbackEmail
	}
	return &auth.Session{
		Token:        resp.Token,
		RefreshToken: resp.RefreshToken,
		ExpiresAt:    expires,
		Email:        email,
	}
}
