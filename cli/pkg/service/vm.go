package service

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/url"

	"github.com/novacron/cli/pkg/api"
)

// vmBase is the canonical VM route prefix.
const vmBase = "/api/v1/vms"

// VMService talks to the canonical VM routes. VMs are scoped to the caller's
// organization by the server: a VM outside it answers 404.
type VMService struct {
	client *api.Client
}

// NewVMService creates a new VM service
func NewVMService(client *api.Client) *VMService {
	return &VMService{client: client}
}

// List returns every VM visible to the caller, newest first, reading every
// page of the paged list.
func (s *VMService) List(ctx context.Context) ([]api.VM, error) {
	vms, err := listAll[api.VM](ctx, s.client, vmBase, nil, "vms", vmPageLimit)
	if err != nil {
		return nil, fmt.Errorf("failed to list VMs: %w", err)
	}
	return vms, nil
}

// Get returns one VM.
func (s *VMService) Get(ctx context.Context, id string) (*api.VM, error) {
	var vm api.VM
	if err := s.client.Get(ctx, vmPath(id, ""), &vm); err != nil {
		return nil, fmt.Errorf("failed to get VM: %w", err)
	}
	return &vm, nil
}

// Create creates a VM; the scheduler places it unless req.NodeID is set.
func (s *VMService) Create(ctx context.Context, req api.VMCreateRequest) (*api.VM, error) {
	var vm api.VM
	if err := s.client.Post(ctx, vmBase, req, &vm); err != nil {
		return nil, fmt.Errorf("failed to create VM: %w", err)
	}
	return &vm, nil
}

// Delete deletes a VM and its row.
func (s *VMService) Delete(ctx context.Context, id string) error {
	if err := s.client.Delete(ctx, vmPath(id, "")); err != nil {
		return fmt.Errorf("failed to delete VM: %w", err)
	}
	return nil
}

// Action runs one power action (start, stop, pause, resume, restart) and
// returns the VM's state afterwards.
func (s *VMService) Action(ctx context.Context, id, action string) (*api.VMActionResult, error) {
	var out api.VMActionResult
	if err := s.client.Post(ctx, vmPath(id, action), nil, &out); err != nil {
		return nil, fmt.Errorf("failed to %s VM: %w", action, err)
	}
	return &out, nil
}

// Migrate moves a VM to another fabric node and waits for the move to end.
func (s *VMService) Migrate(ctx context.Context, id string, req api.VMMigrateRequest) (*api.VMMigrateResult, error) {
	var out api.VMMigrateResult
	if err := s.client.Post(ctx, vmPath(id, "migrate"), req, &out); err != nil {
		return nil, fmt.Errorf("failed to migrate VM: %w", err)
	}
	return &out, nil
}

// Metrics returns the VM's latest recorded sample, or nil when none has been
// recorded yet (the server answers 204).
func (s *VMService) Metrics(ctx context.Context, id string) (*api.VMMetrics, error) {
	resp, err := s.client.Request(ctx, http.MethodGet, vmPath(id, "metrics"), nil)
	if err != nil {
		return nil, fmt.Errorf("failed to get VM metrics: %w", err)
	}
	defer resp.Body.Close()

	if resp.StatusCode == http.StatusNoContent {
		return nil, nil
	}

	var out api.VMMetrics
	if err := json.NewDecoder(resp.Body).Decode(&out); err != nil {
		return nil, fmt.Errorf("failed to decode VM metrics: %w", err)
	}
	return &out, nil
}

// vmPath builds /api/v1/vms/{id}[/suffix] with the id path-escaped.
func vmPath(id, suffix string) string {
	path := vmBase + "/" + url.PathEscape(id)
	if suffix != "" {
		path += "/" + suffix
	}
	return path
}
