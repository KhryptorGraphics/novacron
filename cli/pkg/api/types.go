package api

// Wire types of the canonical api-server routes the CLI calls outside the
// fabric and marketplace groups: authentication, VMs and VM backups. Field
// names follow the server's JSON exactly (backend/cmd/api-server).

// LoginRequest is the body of POST /api/auth/login. The server accepts an
// email or a username as the identifier.
type LoginRequest struct {
	Email    string `json:"email,omitempty"`
	Username string `json:"username,omitempty"`
	Password string `json:"password"`
}

// TwoFactorLoginRequest completes a login that answered requires_2fa.
type TwoFactorLoginRequest struct {
	TempToken    string `json:"temp_token"`
	Code         string `json:"code"`
	IsBackupCode bool   `json:"is_backup_code,omitempty"`
}

// AuthUser is the user object carried by the login, refresh and me answers.
type AuthUser struct {
	ID               string   `json:"id"`
	Email            string   `json:"email"`
	Role             string   `json:"role"`
	Roles            []string `json:"roles"`
	TenantID         string   `json:"tenant_id"`
	Status           string   `json:"status"`
	TwoFactorEnabled bool     `json:"two_factor_enabled"`
}

// AuthResponse is the answer of POST /api/auth/login, /api/auth/refresh and
// /api/auth/2fa/verify-login. When the account has two-factor authentication
// enabled, login answers Requires2FA with a TempToken instead of a session.
type AuthResponse struct {
	Token        string   `json:"token"`
	RefreshToken string   `json:"refreshToken"`
	ExpiresAt    string   `json:"expiresAt"`
	User         AuthUser `json:"user"`
	Requires2FA  bool     `json:"requires_2fa,omitempty"`
	TempToken    string   `json:"temp_token,omitempty"`
}

// AuthSession is the session object of GET /api/auth/me.
type AuthSession struct {
	ID        string `json:"id"`
	ExpiresAt string `json:"expiresAt"`
}

// Me is the answer of GET /api/auth/me.
type Me struct {
	User    AuthUser     `json:"user"`
	Session *AuthSession `json:"session,omitempty"`
}

// VM is one row of GET /api/v1/vms and the answer of GET /api/v1/vms/{id}.
// node_id and organization_id are null for unplaced or unattributed VMs.
type VM struct {
	ID             string  `json:"id"`
	Name           string  `json:"name"`
	State          string  `json:"state"`
	Status         string  `json:"status"`
	VCPUs          int     `json:"vcpus"`
	MemoryMB       int     `json:"memory_mb"`
	DiskGB         int     `json:"disk_gb"`
	NodeID         *string `json:"node_id"`
	OrganizationID *string `json:"organization_id"`
	CreatedAt      string  `json:"created_at,omitempty"`
	UpdatedAt      string  `json:"updated_at,omitempty"`
	// Set on the create answer: where placement put the VM and which policy
	// chose the node.
	PlacedOn string `json:"placed_on,omitempty"`
	PlacedBy string `json:"placed_by,omitempty"`
	// Set on the backup-restore answer.
	RestoredFrom string `json:"restored_from,omitempty"`
}

// VMCreateRequest is the body of POST /api/v1/vms. An empty NodeID lets the
// cluster scheduler place the VM.
type VMCreateRequest struct {
	Name       string `json:"name"`
	VCPUs      int    `json:"vcpus,omitempty"`
	MemoryMB   int    `json:"memory_mb,omitempty"`
	DiskSizeGB int    `json:"disk_size_gb,omitempty"`
	Image      string `json:"image,omitempty"`
	NodeID     string `json:"node_id,omitempty"`
	NetworkID  string `json:"network_id,omitempty"`
	// PCIDevices passes host PCI devices (BDFs) through; admins only, each
	// listed in the creating node's NOVACRON_PCI_ALLOWLIST.
	PCIDevices []string `json:"pci_devices,omitempty"`
}

// VMActionResult is the answer of the start, stop, pause, resume and restart
// routes: the VM's state after the action.
type VMActionResult struct {
	ID    string `json:"id"`
	State string `json:"state"`
}

// VMMigrateRequest is the body of POST /api/v1/vms/{id}/migrate.
type VMMigrateRequest struct {
	TargetNode    string `json:"target_node"`
	MigrationType string `json:"migration_type,omitempty"`
}

// VMMigrateResult is the answer of a completed migration. Warnings carries the
// server's cross-architecture notice when the target's CPU differs.
type VMMigrateResult struct {
	ID       string   `json:"id"`
	State    string   `json:"state"`
	NodeID   string   `json:"node_id"`
	Warnings []string `json:"warnings,omitempty"`
}

// VMMetrics is the answer of GET /api/v1/vms/{id}/metrics. The route answers
// 204 when no sample has been recorded yet.
type VMMetrics struct {
	ID          string  `json:"id"`
	CPUUsage    float64 `json:"cpu_usage"`
	MemoryUsage float64 `json:"memory_usage"`
}

// VMBackup is one full-disk backup of a KVM guest (GET /api/v1/backups).
type VMBackup struct {
	ID             string  `json:"id"`
	VMID           string  `json:"vm_id"`
	VMName         string  `json:"vm_name"`
	OrganizationID *string `json:"organization_id"`
	NodeID         string  `json:"node_id"`
	SizeBytes      int64   `json:"size_bytes"`
	SHA256         string  `json:"sha256"`
	Status         string  `json:"status"`
	Error          string  `json:"error"`
	CreatedAt      string  `json:"created_at"`
	CompletedAt    *string `json:"completed_at"`
	// Path is only reported to admins.
	Path string `json:"path,omitempty"`
}

// VMBackupStarted is the 202 answer of POST /api/v1/vms/{id}/backups.
type VMBackupStarted struct {
	BackupID string `json:"backup_id"`
	Status   string `json:"status"`
}

// Image is one boot image in a node's image directory (GET /api/images). VM
// and order requests name an image by Name.
type Image struct {
	Name      string `json:"name"`
	SizeBytes int64  `json:"size_bytes"`
	Format    string `json:"format"`
}
