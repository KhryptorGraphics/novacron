package service

import (
	"context"
	"fmt"
	"net/url"

	"github.com/novacron/cli/pkg/api"
)

// backupBase is the canonical backup route prefix.
const backupBase = "/api/v1/backups"

// backupListLimit is the largest ?limit= the backup lists accept; they have no
// pages.
const backupListLimit = 10000

// BackupService talks to the VM backup routes: full-disk copies of KVM guests
// taken with the guest paused, restorable on any fabric node.
type BackupService struct {
	client *api.Client
}

// NewBackupService creates a new backup service
func NewBackupService(client *api.Client) *BackupService {
	return &BackupService{client: client}
}

// Create starts a backup of the VM and returns its id; the copy runs in the
// background on the server.
func (s *BackupService) Create(ctx context.Context, vmID string) (*api.VMBackupStarted, error) {
	var out api.VMBackupStarted
	if err := s.client.Post(ctx, vmPath(vmID, "backups"), nil, &out); err != nil {
		return nil, fmt.Errorf("failed to start backup: %w", err)
	}
	return &out, nil
}

// List returns the caller's backups, newest first; a non-empty vmID narrows
// the list to that VM. The server returns at most 10000; truncated reports
// that more match.
func (s *BackupService) List(ctx context.Context, vmID string) (backups []api.VMBackup, truncated bool, err error) {
	path := backupBase
	if vmID != "" {
		path = vmPath(vmID, "backups")
	}

	var out struct {
		Backups   []api.VMBackup `json:"backups"`
		Truncated bool           `json:"truncated"`
	}
	if err := s.client.Get(ctx, fmt.Sprintf("%s?limit=%d", path, backupListLimit), &out); err != nil {
		return nil, false, fmt.Errorf("failed to list backups: %w", err)
	}
	return out.Backups, out.Truncated, nil
}

// Get returns one backup.
func (s *BackupService) Get(ctx context.Context, id string) (*api.VMBackup, error) {
	var out api.VMBackup
	if err := s.client.Get(ctx, backupPath(id, ""), &out); err != nil {
		return nil, fmt.Errorf("failed to get backup: %w", err)
	}
	return &out, nil
}

// Restore creates a new VM named name from a completed backup. An empty
// nodeID restores on the node holding the file; another node id has the
// holder stream the file to that node and restore it there.
func (s *BackupService) Restore(ctx context.Context, id, name, nodeID string) (*api.VM, error) {
	body := map[string]string{"name": name}
	if nodeID != "" {
		body["node_id"] = nodeID
	}
	var out api.VM
	if err := s.client.Post(ctx, backupPath(id, "restore"), body, &out); err != nil {
		return nil, fmt.Errorf("failed to restore backup: %w", err)
	}
	return &out, nil
}

// Delete removes a backup's file and row.
func (s *BackupService) Delete(ctx context.Context, id string) error {
	if err := s.client.Delete(ctx, backupPath(id, "")); err != nil {
		return fmt.Errorf("failed to delete backup: %w", err)
	}
	return nil
}

func backupPath(id, suffix string) string {
	path := backupBase + "/" + url.PathEscape(id)
	if suffix != "" {
		path += "/" + suffix
	}
	return path
}
