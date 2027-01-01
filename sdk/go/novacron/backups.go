package novacron

import (
	"context"
	"net/http"
	"net/url"
	"strconv"
)

const backupBase = "/api/v1/backups"

// backupListLimit is the largest ?limit= the backup lists accept; they have no
// pages.
const backupListLimit = 10000

// Backup is one full-disk copy of a KVM guest, taken with the guest paused.
type Backup struct {
	ID             string  `json:"id"`
	VMID           string  `json:"vm_id"`
	VMName         string  `json:"vm_name"`
	OrganizationID *string `json:"organization_id"`
	NodeID         string  `json:"node_id"`
	SizeBytes      int64   `json:"size_bytes"`
	SHA256         string  `json:"sha256"`
	// Status is running, completed or failed.
	Status      string  `json:"status"`
	Error       string  `json:"error"`
	CreatedAt   string  `json:"created_at"`
	CompletedAt *string `json:"completed_at"`
	// Path is reported to admins only.
	Path string `json:"path,omitempty"`
}

// BackupStarted is the answer of CreateBackup; the copy runs on the server.
type BackupStarted struct {
	BackupID string `json:"backup_id"`
	Status   string `json:"status"`
}

// CreateBackup starts a backup of a VM.
func (c *Client) CreateBackup(ctx context.Context, vmID string) (*BackupStarted, error) {
	var out BackupStarted
	if _, err := c.do(ctx, http.MethodPost, vmBase+"/"+escape(vmID)+"/backups", nil, nil, &out, nil); err != nil {
		return nil, err
	}
	return &out, nil
}

// ListBackups returns the caller's backups, newest first; a non-empty vmID
// narrows them to that VM. The server returns at most 10000; truncated reports
// that more match.
func (c *Client) ListBackups(ctx context.Context, vmID string) (backups []Backup, truncated bool, err error) {
	path := backupBase
	if vmID != "" {
		path = vmBase + "/" + escape(vmID) + "/backups"
	}
	var out struct {
		Backups   []Backup `json:"backups"`
		Truncated bool     `json:"truncated"`
	}
	query := url.Values{"limit": {strconv.Itoa(backupListLimit)}}
	_, err = c.do(ctx, http.MethodGet, path, query, nil, &out, nil)
	return out.Backups, out.Truncated, err
}

// GetBackup returns one backup.
func (c *Client) GetBackup(ctx context.Context, id string) (*Backup, error) {
	var out Backup
	if _, err := c.do(ctx, http.MethodGet, backupBase+"/"+escape(id), nil, nil, &out, nil); err != nil {
		return nil, err
	}
	return &out, nil
}

// RestoreBackup creates a new VM named name from a completed backup. An empty
// nodeID restores on the node holding the file; another fabric node id has
// the holder stream the file there (checked against its SHA-256) first.
func (c *Client) RestoreBackup(ctx context.Context, id, name, nodeID string) (*VM, error) {
	body := map[string]string{"name": name}
	if nodeID != "" {
		body["node_id"] = nodeID
	}
	var out VM
	if _, err := c.do(ctx, http.MethodPost, backupBase+"/"+escape(id)+"/restore", nil, body, &out, nil); err != nil {
		return nil, err
	}
	return &out, nil
}

// DeleteBackup removes a backup's file and record.
func (c *Client) DeleteBackup(ctx context.Context, id string) error {
	_, err := c.do(ctx, http.MethodDelete, backupBase+"/"+escape(id), nil, nil, nil, nil)
	return err
}
