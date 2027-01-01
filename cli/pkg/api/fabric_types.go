package api

// Types for the bandwidth-aware peer-to-peer compute fabric (API v1):
// node inventory with live link state, compute jobs placed on a node, and bulk
// data transfers between nodes.

// FabricNode is one node's live capacity plus its measured link profile.
type FabricNode struct {
	NodeID         string `json:"node_id"`
	Addr           string `json:"addr,omitempty"`
	Arch           string `json:"arch"`
	Cores          int    `json:"cores"`
	MemTotalMB     int64  `json:"mem_total_mb"`
	MemAllocatedMB int64  `json:"mem_allocated_mb"`
	StorageTotalGB int64  `json:"storage_total_gb"`
	StorageFreeGB  int64  `json:"storage_free_gb"`
	// VMCount is reported to admins only.
	VMCount   *int               `json:"vm_count,omitempty"`
	Reachable bool               `json:"reachable"`
	Link      *FabricLinkProfile `json:"link"`
}

// FabricLinkDirection is a bandwidth measurement in one direction relative to
// the reporting node.
type FabricLinkDirection struct {
	ThroughputBps float64 `json:"throughput_bps"`
	ProbeBytes    int     `json:"probe_bytes"`
	MeasuredAt    string  `json:"measured_at"`
	Stale         bool    `json:"stale"`
}

// FabricLinkProfile reports inbound and outbound peer rates independently.
type FabricLinkProfile struct {
	RTTMS         float64              `json:"rtt_ms"`
	LastHeartbeat string               `json:"last_heartbeat"`
	RTTStale      bool                 `json:"rtt_stale"`
	Inbound       *FabricLinkDirection `json:"inbound,omitempty"`
	Outbound      *FabricLinkDirection `json:"outbound,omitempty"`
	Stale         bool                 `json:"stale"`
}

// FabricJobSpec is the POST /api/compute/jobs request body.
type FabricJobSpec struct {
	Name        string            `json:"name,omitempty"`
	Command     string            `json:"command"`
	Args        []string          `json:"args,omitempty"`
	Env         map[string]string `json:"env,omitempty"`
	NodeID      string            `json:"node_id,omitempty"`
	BytesToMove int               `json:"bytes_to_move,omitempty"`
	MemoryMB    int               `json:"memory_mb,omitempty"`
	VCPUs       int               `json:"vcpus,omitempty"`
}

// FabricPlacement is the placement cost's observable decision.
type FabricPlacement struct {
	Decision      string   `json:"decision"`
	CostEstimateS *float64 `json:"cost_estimate_s,omitempty"`
	Reason        string   `json:"reason"`
}

// FabricJobSubmission is the 201 response to a job submission.
type FabricJobSubmission struct {
	JobID     string           `json:"job_id"`
	VMID      string           `json:"vm_id"`
	NodeID    string           `json:"node_id"`
	Status    string           `json:"status"`
	Placement *FabricPlacement `json:"placement,omitempty"`
}

// FabricJob is one job summary from the job list.
type FabricJob struct {
	JobID     string `json:"job_id"`
	Name      string `json:"name,omitempty"`
	Command   string `json:"command"`
	Status    string `json:"status"`
	NodeID    string `json:"node_id"`
	VMID      string `json:"vm_id"`
	CreatedAt string `json:"created_at"`
	Error     string `json:"error,omitempty"`
	// PlacedBy is the placement decision that chose the node.
	PlacedBy string `json:"placed_by,omitempty"`
	// StatusStale marks a Status the job's node did not confirm (unreachable,
	// unregistered or past the list's time budget): it is the stored one.
	StatusStale bool `json:"status_stale,omitempty"`
}

// FabricJobLogs is the tail of a job's captured output streams.
type FabricJobLogs struct {
	Stdout string `json:"stdout"`
	Stderr string `json:"stderr"`
}

// FabricJobDetail is one job plus its log tails. LogsError carries the reason a
// remote job's logs could not be fetched (Logs then holds empty streams); Logs
// is nil when the job's node is not registered.
type FabricJobDetail struct {
	FabricJob
	// ExitReason says why the process driver ended the job (e.g. a memory
	// limit), when it recorded one.
	ExitReason string         `json:"exit_reason,omitempty"`
	Logs       *FabricJobLogs `json:"logs,omitempty"`
	LogsError  string         `json:"logs_error,omitempty"`
}

// FabricJobCancellation is the response to a job cancel.
type FabricJobCancellation struct {
	Cancelled bool   `json:"cancelled"`
	Status    string `json:"status"`
	Error     string `json:"error,omitempty"`
}

// FabricTransfer is one bulk transfer's progress and the inputs its scheduling
// decision was made from.
type FabricTransfer struct {
	TransferID    string `json:"transfer_id"`
	Kind          string `json:"kind"`
	VMID          string `json:"vm_id"`
	TargetNode    string `json:"target_node"`
	MigrationType string `json:"migration_type,omitempty"`
	Status        string `json:"status"`
	BytesTotal    int64  `json:"bytes_total"`
	BytesMoved    int64  `json:"bytes_moved"`
	// MeasuredBps is the measured throughput in bytes per second; zero until
	// the transfer completes.
	MeasuredBps float64  `json:"measured_bps"`
	Compression string   `json:"compression"`
	ETASeconds  *float64 `json:"eta_seconds,omitempty"`
	// QueuePosition is set while the transfer waits behind others on its link.
	QueuePosition int `json:"queue_position,omitempty"`
	// Error says why a failed transfer failed.
	Error          string                 `json:"error,omitempty"`
	CreatedAt      string                 `json:"created_at"`
	StartedAt      string                 `json:"started_at,omitempty"`
	FinishedAt     string                 `json:"finished_at,omitempty"`
	DecisionInputs map[string]interface{} `json:"decision_inputs,omitempty"`
}

// FabricUsageTotals is one org's measured consumption over the summary
// window, plus the cost estimate from the operator's rate card. A zero rate
// card means "measured but unpriced", not "free".
type FabricUsageTotals struct {
	EgressBytes   float64 `json:"egress_bytes"`
	EgressGB      float64 `json:"egress_gb"`
	Migrations    float64 `json:"migrations"`
	JobSeconds    float64 `json:"job_seconds"`
	VCPUSeconds   float64 `json:"vcpu_seconds"`
	VCPUHours     float64 `json:"vcpu_hours"`
	EstimatedCost float64 `json:"estimated_cost_usd"`
}

// FabricUsageRates is the operator-configured rate card applied to the totals.
type FabricUsageRates struct {
	PerGBEgress  float64 `json:"usd_per_gb_egress"`
	PerVCPUHour  float64 `json:"usd_per_vcpu_hour"`
	PerJobSecond float64 `json:"usd_per_job_second"`
	PerMigration float64 `json:"usd_per_migration"`
}

// FabricUsageSummary is the billing summary endpoint's payload.
type FabricUsageSummary struct {
	OrgID    string            `json:"org_id,omitempty"`
	From     string            `json:"from"`
	To       string            `json:"to"`
	Totals   FabricUsageTotals `json:"totals"`
	RateCard FabricUsageRates  `json:"rate_card"`
	Note     string            `json:"note,omitempty"`
}

// FabricInvoice is one numbered, priced document for an organization and a
// billing period, with optional payment provenance.
type FabricInvoice struct {
	ID             string `json:"id"`
	Number         string `json:"number"`
	OrganizationID string `json:"organization_id"`
	PeriodStart    string `json:"period_start"`
	PeriodEnd      string `json:"period_end"`
	Currency       string `json:"currency"`
	TotalCents     int64  `json:"total_cents"`
	Status         string `json:"status"`
	PaymentURL     string `json:"payment_url,omitempty"`
	IssuedAt       string `json:"issued_at"`
	PaidAt         string `json:"paid_at,omitempty"`
}
