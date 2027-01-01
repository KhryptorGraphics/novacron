package novacron

import (
	"context"
	"net/http"
	"net/url"
)

// Node is one fabric node's live capacity and its measured link to the node
// that answered. Link is nil for that node itself or an unmeasured peer.
type Node struct {
	NodeID         string `json:"node_id"`
	Addr           string `json:"addr,omitempty"`
	Arch           string `json:"arch"`
	Cores          int    `json:"cores"`
	MemTotalMB     int64  `json:"mem_total_mb"`
	MemAllocatedMB int64  `json:"mem_allocated_mb"`
	StorageTotalGB int64  `json:"storage_total_gb"`
	StorageFreeGB  int64  `json:"storage_free_gb"`
	// VMCount is reported to admins only.
	VMCount   *int         `json:"vm_count,omitempty"`
	Reachable bool         `json:"reachable"`
	Link      *LinkProfile `json:"link"`
}

// LinkProfile is a peer link's round-trip time and directional throughput.
type LinkProfile struct {
	RTTMS         float64        `json:"rtt_ms"`
	LastHeartbeat string         `json:"last_heartbeat"`
	RTTStale      bool           `json:"rtt_stale"`
	Stale         bool           `json:"stale"`
	Inbound       *LinkDirection `json:"inbound,omitempty"`
	Outbound      *LinkDirection `json:"outbound,omitempty"`
}

// LinkDirection is one measured direction of a link.
type LinkDirection struct {
	ThroughputBps float64 `json:"throughput_bps"`
	ProbeBytes    int     `json:"probe_bytes"`
	MeasuredAt    string  `json:"measured_at"`
	Stale         bool    `json:"stale"`
}

// JobSpec describes a fabric job: a native command run in a Process VM on the
// node the placement cost picks (or NodeID).
type JobSpec struct {
	Name        string            `json:"name,omitempty"`
	Command     string            `json:"command"`
	Args        []string          `json:"args,omitempty"`
	Env         map[string]string `json:"env,omitempty"`
	NodeID      string            `json:"node_id,omitempty"`
	BytesToMove int               `json:"bytes_to_move,omitempty"`
	MemoryMB    int               `json:"memory_mb,omitempty"`
	VCPUs       int               `json:"vcpus,omitempty"`
}

// Placement is the placement cost's decision for a job.
type Placement struct {
	Decision      string   `json:"decision"`
	CostEstimateS *float64 `json:"cost_estimate_s,omitempty"`
	Reason        string   `json:"reason"`
}

// JobSubmission is the answer of SubmitJob.
type JobSubmission struct {
	JobID     string     `json:"job_id"`
	VMID      string     `json:"vm_id"`
	NodeID    string     `json:"node_id"`
	Status    string     `json:"status"`
	Placement *Placement `json:"placement,omitempty"`
}

// Job is one fabric job. Logs and ExitReason are set by GetJob; LogsError says
// why a remote job's logs could not be fetched (Logs then holds empty streams).
type Job struct {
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
	// StatusStale marks a Status the job's node did not confirm (ListJobs).
	StatusStale bool `json:"status_stale,omitempty"`
	// ExitReason says why the process driver ended the job, e.g. a memory limit.
	ExitReason string   `json:"exit_reason,omitempty"`
	Logs       *JobLogs `json:"logs,omitempty"`
	LogsError  string   `json:"logs_error,omitempty"`
}

// JobLogs is the tail of a job's output streams.
type JobLogs struct {
	Stdout string `json:"stdout"`
	Stderr string `json:"stderr"`
}

// JobCancellation is the answer of CancelJob.
type JobCancellation struct {
	Cancelled bool   `json:"cancelled"`
	Status    string `json:"status"`
	Error     string `json:"error,omitempty"`
}

// TransferRequest migrates a VM on the server the client talks to onto another
// fabric node. Only migrations are admitted as transfers.
type TransferRequest struct {
	VMID          string `json:"vm_id"`
	TargetNode    string `json:"target_node"`
	MigrationType string `json:"migration_type,omitempty"`
	// BytesEstimated defaults to the VM's memory size.
	BytesEstimated int64 `json:"bytes_estimated,omitempty"`
	// CompressionOverride forces "none", "zstd-multifd" or "xbzrle" instead of
	// the server's automatic choice.
	CompressionOverride string `json:"compression_override,omitempty"`
}

// TransferDecisionInputs is what the transfer's compression choice was made
// from. LinkBps is zero when the link was not measured.
type TransferDecisionInputs struct {
	LinkBps        float64 `json:"link_bps"`
	LinkMeasured   bool    `json:"link_measured"`
	SampleRatio    float64 `json:"sample_ratio"`
	SampleBytes    int64   `json:"sample_bytes"`
	ThresholdBps   float64 `json:"threshold_bps"`
	ThresholdRatio float64 `json:"threshold_ratio"`
	Reason         string  `json:"reason"`
}

// TransferSubmission is the answer of SubmitTransfer. ETASeconds is set only
// for a queued transfer on a measured link; Warnings carries e.g. a CPU
// architecture notice.
type TransferSubmission struct {
	TransferID     string                 `json:"transfer_id"`
	Status         string                 `json:"status"`
	ETASeconds     *float64               `json:"eta_seconds"`
	QueuePosition  int                    `json:"queue_position"`
	Compression    string                 `json:"compression"`
	DecisionInputs TransferDecisionInputs `json:"decision_inputs"`
	Warnings       []string               `json:"warnings,omitempty"`
}

// Transfer is one admitted transfer. MeasuredBps is in bytes per second and
// set once it completes; Error says why a failed one failed.
type Transfer struct {
	TransferID     string                 `json:"transfer_id"`
	Kind           string                 `json:"kind"`
	VMID           string                 `json:"vm_id"`
	TargetNode     string                 `json:"target_node"`
	MigrationType  string                 `json:"migration_type,omitempty"`
	Status         string                 `json:"status"`
	Compression    string                 `json:"compression"`
	BytesTotal     int64                  `json:"bytes_total"`
	BytesMoved     int64                  `json:"bytes_moved"`
	MeasuredBps    float64                `json:"measured_bps"`
	ETASeconds     *float64               `json:"eta_seconds,omitempty"`
	QueuePosition  int                    `json:"queue_position,omitempty"`
	Error          string                 `json:"error,omitempty"`
	DecisionInputs TransferDecisionInputs `json:"decision_inputs"`
	CreatedAt      string                 `json:"created_at"`
	StartedAt      *string                `json:"started_at,omitempty"`
	FinishedAt     *string                `json:"finished_at,omitempty"`
}

// UsageSummary is an organization's measured consumption over the trailing
// window with the operator's rate card applied.
type UsageSummary struct {
	OrgID  string `json:"org_id,omitempty"`
	From   string `json:"from"`
	To     string `json:"to"`
	Totals struct {
		EgressBytes      float64 `json:"egress_bytes"`
		EgressGB         float64 `json:"egress_gb"`
		Migrations       float64 `json:"migrations"`
		JobSeconds       float64 `json:"job_seconds"`
		VCPUSeconds      float64 `json:"vcpu_seconds"`
		VCPUHours        float64 `json:"vcpu_hours"`
		EstimatedCostUSD float64 `json:"estimated_cost_usd"`
	} `json:"totals"`
	RateCard struct {
		USDPerGBEgress  float64 `json:"usd_per_gb_egress"`
		USDPerVCPUHour  float64 `json:"usd_per_vcpu_hour"`
		USDPerJobSecond float64 `json:"usd_per_job_second"`
		USDPerMigration float64 `json:"usd_per_migration"`
	} `json:"rate_card"`
	Note string `json:"note,omitempty"`
}

// Invoice is a numbered, priced document for one organization and period.
// Lines is set by GetInvoice.
type Invoice struct {
	ID               string        `json:"id"`
	Number           string        `json:"number"`
	OrganizationID   string        `json:"organization_id"`
	PeriodStart      string        `json:"period_start"`
	PeriodEnd        string        `json:"period_end"`
	Currency         string        `json:"currency"`
	TotalCents       int64         `json:"total_cents"`
	Status           string        `json:"status"`
	PaymentProvider  string        `json:"payment_provider,omitempty"`
	PaymentReference string        `json:"payment_reference,omitempty"`
	PaymentURL       string        `json:"payment_url,omitempty"`
	IssuedAt         string        `json:"issued_at"`
	PaidAt           *string       `json:"paid_at,omitempty"`
	Lines            []InvoiceLine `json:"lines,omitempty"`
}

// InvoiceLine is one priced line of an invoice.
type InvoiceLine struct {
	Kind         string  `json:"kind"`
	Description  string  `json:"description"`
	Unit         string  `json:"unit"`
	Quantity     float64 `json:"quantity"`
	UnitPriceUSD float64 `json:"unit_price_usd"`
	AmountCents  int64   `json:"amount_cents"`
	FeeCents     int64   `json:"fee_cents"`
	OrderID      string  `json:"order_id,omitempty"`
	OfferID      string  `json:"offer_id,omitempty"`
}

// ListNodes returns every fabric node with its capacity and link state.
func (c *Client) ListNodes(ctx context.Context) ([]Node, error) {
	var out struct {
		Nodes []Node `json:"nodes"`
	}
	_, err := c.do(ctx, http.MethodGet, "/api/cluster/nodes", nil, nil, &out, nil)
	return out.Nodes, err
}

// SubmitJob places and starts a fabric job. The job runs a native command on
// a fabric node (sandboxed where the node enables bubblewrap); the call sends
// the trusted-operator marker the route requires, and the server still checks
// that the caller is an admin.
func (c *Client) SubmitJob(ctx context.Context, spec JobSpec) (*JobSubmission, error) {
	var out JobSubmission
	header := http.Header{TrustedOperatorHeader: []string{"1"}}
	if _, err := c.do(ctx, http.MethodPost, "/api/compute/jobs", nil, spec, &out, header); err != nil {
		return nil, err
	}
	return &out, nil
}

// ListJobs returns the fabric's jobs, newest first.
func (c *Client) ListJobs(ctx context.Context) ([]Job, error) {
	var out struct {
		Jobs []Job `json:"jobs"`
	}
	_, err := c.do(ctx, http.MethodGet, "/api/compute/jobs", nil, nil, &out, nil)
	return out.Jobs, err
}

// GetJob returns one job with the tail of its output.
func (c *Client) GetJob(ctx context.Context, id string) (*Job, error) {
	var out Job
	if _, err := c.do(ctx, http.MethodGet, "/api/compute/jobs/"+escape(id), nil, nil, &out, nil); err != nil {
		return nil, err
	}
	return &out, nil
}

// CancelJob stops a job's executor VM.
func (c *Client) CancelJob(ctx context.Context, id string) (*JobCancellation, error) {
	var out JobCancellation
	if _, err := c.do(ctx, http.MethodPost, "/api/compute/jobs/"+escape(id)+"/cancel", nil, nil, &out, nil); err != nil {
		return nil, err
	}
	return &out, nil
}

// SubmitTransfer starts a migration, or queues it behind others on that link,
// and returns at once; follow it with GetTransfer. It needs the operator role.
func (c *Client) SubmitTransfer(ctx context.Context, req TransferRequest) (*TransferSubmission, error) {
	body := struct {
		Kind string `json:"kind"`
		TransferRequest
	}{"migration", req}
	var out TransferSubmission
	if _, err := c.do(ctx, http.MethodPost, "/api/transfers", nil, body, &out, nil); err != nil {
		return nil, err
	}
	return &out, nil
}

// ListTransfers returns the transfers this server admitted, newest first.
func (c *Client) ListTransfers(ctx context.Context) ([]Transfer, error) {
	var out struct {
		Transfers []Transfer `json:"transfers"`
	}
	_, err := c.do(ctx, http.MethodGet, "/api/transfers", nil, nil, &out, nil)
	return out.Transfers, err
}

// GetTransfer returns one transfer.
func (c *Client) GetTransfer(ctx context.Context, id string) (*Transfer, error) {
	var out Transfer
	if _, err := c.do(ctx, http.MethodGet, "/api/transfers/"+escape(id), nil, nil, &out, nil); err != nil {
		return nil, err
	}
	return &out, nil
}

// GetUsageSummary returns the caller's organization's usage; admins may pass
// another orgID.
func (c *Client) GetUsageSummary(ctx context.Context, orgID string) (*UsageSummary, error) {
	query := url.Values{}
	if orgID != "" {
		query.Set("org_id", orgID)
	}
	var out UsageSummary
	if _, err := c.do(ctx, http.MethodGet, "/api/billing/usage/summary", query, nil, &out, nil); err != nil {
		return nil, err
	}
	return &out, nil
}

// ListInvoices returns every invoice newest first (all pages), without lines. status ("open",
// "paid", "void") and orgID (admins) are optional.
func (c *Client) ListInvoices(ctx context.Context, orgID, status string) ([]Invoice, error) {
	query := url.Values{}
	if orgID != "" {
		query.Set("org_id", orgID)
	}
	if status != "" {
		query.Set("status", status)
	}
	return listAll[Invoice](ctx, c, "/api/billing/invoices", query, "invoices", listPageLimit)
}

// GetInvoice returns one invoice with its lines.
func (c *Client) GetInvoice(ctx context.Context, id string) (*Invoice, error) {
	var out Invoice
	if _, err := c.do(ctx, http.MethodGet, "/api/billing/invoices/"+escape(id), nil, nil, &out, nil); err != nil {
		return nil, err
	}
	return &out, nil
}
