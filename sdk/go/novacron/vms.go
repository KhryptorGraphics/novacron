package novacron

import (
	"context"
	"net/http"
)

const vmBase = "/api/v1/vms"

// VM is one virtual machine. NodeID and OrganizationID are nil for an
// unplaced or unattributed VM. State reconciles the stored state with the
// hypervisor's live one.
type VM struct {
	ID             string  `json:"id"`
	Name           string  `json:"name"`
	State          string  `json:"state"`
	VCPUs          int     `json:"vcpus"`
	MemoryMB       int     `json:"memory_mb"`
	DiskGB         int     `json:"disk_gb"`
	NodeID         *string `json:"node_id"`
	OrganizationID *string `json:"organization_id"`
	CreatedAt      string  `json:"created_at,omitempty"`
	UpdatedAt      string  `json:"updated_at,omitempty"`
	// PlacedOn and PlacedBy are set on the create answer: the chosen node and
	// the placement policy that chose it.
	PlacedOn string `json:"placed_on,omitempty"`
	PlacedBy string `json:"placed_by,omitempty"`
	// RestoredFrom is set on the backup-restore answer.
	RestoredFrom string `json:"restored_from,omitempty"`
}

// CreateVMRequest describes a new KVM guest. An empty NodeID lets the
// cluster scheduler place it. Image is the file name of an image in the
// target node's image directory (see ListImages); empty boots a blank disk.
// Creating, powering and deleting VMs needs the operator role or above.
type CreateVMRequest struct {
	Name       string `json:"name"`
	VCPUs      int    `json:"vcpus,omitempty"`
	MemoryMB   int    `json:"memory_mb,omitempty"`
	DiskSizeGB int    `json:"disk_size_gb,omitempty"`
	Image      string `json:"image,omitempty"`
	NodeID     string `json:"node_id,omitempty"`
	NetworkID  string `json:"network_id,omitempty"`
	// PCIDevices passes host PCI devices (BDFs, e.g. "0000:01:00.0") through
	// to the guest. Admins only, and each must be listed in the creating node's
	// NOVACRON_PCI_ALLOWLIST.
	PCIDevices []string `json:"pci_devices,omitempty"`
}

// VMState is the answer of a power action.
type VMState struct {
	ID    string `json:"id"`
	State string `json:"state"`
}

// MigrateResult is the answer of a completed migration. Warnings carries the
// server's notice when the target's CPU architecture differs.
type MigrateResult struct {
	ID       string   `json:"id"`
	State    string   `json:"state"`
	NodeID   string   `json:"node_id"`
	Warnings []string `json:"warnings,omitempty"`
}

// VMMetrics is a VM's latest recorded sample, in percent.
type VMMetrics struct {
	ID          string  `json:"id"`
	CPUUsage    float64 `json:"cpu_usage"`
	MemoryUsage float64 `json:"memory_usage"`
}

// PowerAction is one of the VM power routes.
type PowerAction string

// Power actions.
const (
	Start   PowerAction = "start"
	Stop    PowerAction = "stop"
	Pause   PowerAction = "pause"
	Resume  PowerAction = "resume"
	Restart PowerAction = "restart"
)

// ListVMs returns every VM visible to the caller, newest first, reading
// every page of the paged list.
func (c *Client) ListVMs(ctx context.Context) ([]VM, error) {
	return listAll[VM](ctx, c, vmBase, nil, "vms", vmPageLimit)
}

// GetVM returns one VM.
func (c *Client) GetVM(ctx context.Context, id string) (*VM, error) {
	var out VM
	if _, err := c.do(ctx, http.MethodGet, vmBase+"/"+escape(id), nil, nil, &out, nil); err != nil {
		return nil, err
	}
	return &out, nil
}

// CreateVM creates a VM; it is created stopped (start it with PowerVM).
func (c *Client) CreateVM(ctx context.Context, req CreateVMRequest) (*VM, error) {
	var out VM
	if _, err := c.do(ctx, http.MethodPost, vmBase, nil, req, &out, nil); err != nil {
		return nil, err
	}
	return &out, nil
}

// DeleteVM deletes a VM and its disk.
func (c *Client) DeleteVM(ctx context.Context, id string) error {
	_, err := c.do(ctx, http.MethodDelete, vmBase+"/"+escape(id), nil, nil, nil, nil)
	return err
}

// PowerVM runs a power action and returns the VM's state afterwards.
func (c *Client) PowerVM(ctx context.Context, id string, action PowerAction) (*VMState, error) {
	var out VMState
	if _, err := c.do(ctx, http.MethodPost, vmBase+"/"+escape(id)+"/"+string(action), nil, nil, &out, nil); err != nil {
		return nil, err
	}
	return &out, nil
}

// MigrateVM moves a VM to another fabric node and waits for the move to end
// (live for a running guest). Use a context deadline of several minutes.
func (c *Client) MigrateVM(ctx context.Context, id, targetNode string) (*MigrateResult, error) {
	var out MigrateResult
	body := map[string]string{"target_node": targetNode}
	if _, err := c.do(ctx, http.MethodPost, vmBase+"/"+escape(id)+"/migrate", nil, body, &out, nil); err != nil {
		return nil, err
	}
	return &out, nil
}

// GetVMMetrics returns the VM's latest recorded sample, or nil when none has
// been recorded yet.
func (c *Client) GetVMMetrics(ctx context.Context, id string) (*VMMetrics, error) {
	var out VMMetrics
	noContent, err := c.do(ctx, http.MethodGet, vmBase+"/"+escape(id)+"/metrics", nil, nil, &out, nil)
	if err != nil || noContent {
		return nil, err
	}
	return &out, nil
}
