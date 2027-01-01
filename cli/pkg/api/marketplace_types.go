package api

// Types for the compute marketplace (/api/marketplace): operators sell capacity
// on their fabric nodes as offers, buyers order KVM guests on those offers.
// Money in *_cents fields is integer US cents; usd_* prices are dollars.

// MarketplaceOfferNode is the live capacity of the node an offer sells.
type MarketplaceOfferNode struct {
	Arch           string `json:"arch"`
	Cores          int    `json:"cores"`
	MemTotalMB     int64  `json:"mem_total_mb"`
	MemAvailableMB int64  `json:"mem_available_mb"`
	StorageFreeGB  int64  `json:"storage_free_gb"`
	Reachable      bool   `json:"reachable"`
}

// MarketplaceOfferLink is the measured link from the catalog node to the
// offer's node; a half that was not measured is nil.
type MarketplaceOfferLink struct {
	RTTMS         *float64 `json:"rtt_ms,omitempty"`
	ThroughputBps *float64 `json:"throughput_bps,omitempty"`
}

// MarketplaceReview is one buyer's rating of an offer.
type MarketplaceReview struct {
	Rating    int    `json:"rating"`
	Comment   string `json:"comment"`
	CreatedAt string `json:"created_at"`
}

// MarketplaceOffer is capacity an operator sells on one fabric node. Node and
// Link are nil when the node reports no capacity or the link is unmeasured.
type MarketplaceOffer struct {
	ID                     string                `json:"id"`
	OperatorOrganizationID string                `json:"operator_organization_id"`
	OperatorName           string                `json:"operator_name"`
	NodeID                 string                `json:"node_id"`
	Title                  string                `json:"title"`
	Description            string                `json:"description"`
	Tags                   []string              `json:"tags"`
	USDPerVCPUHour         float64               `json:"usd_per_vcpu_hour"`
	USDPerGBEgress         float64               `json:"usd_per_gb_egress"`
	USDPerMigration        float64               `json:"usd_per_migration"`
	MaxVCPUs               int                   `json:"max_vcpus"`
	MaxMemoryMB            int                   `json:"max_memory_mb"`
	MaxDiskGB              int                   `json:"max_disk_gb"`
	Status                 string                `json:"status"`
	CreatedAt              string                `json:"created_at"`
	UpdatedAt              string                `json:"updated_at"`
	Node                   *MarketplaceOfferNode `json:"node"`
	Link                   *MarketplaceOfferLink `json:"link"`
	RatingAvg              float64               `json:"rating_avg"`
	RatingCount            int                   `json:"rating_count"`
	Reviews                []MarketplaceReview   `json:"reviews,omitempty"`
}

// MarketplaceOfferFilter narrows the offer list. Empty fields are not sent.
type MarketplaceOfferFilter struct {
	Arch string
	Sort string
}

// MarketplaceOrderRequest is the payload that buys a KVM guest on an offer.
type MarketplaceOrderRequest struct {
	OfferID    string `json:"offer_id"`
	Name       string `json:"name"`
	VCPUs      int    `json:"vcpus"`
	MemoryMB   int    `json:"memory_mb"`
	DiskSizeGB int    `json:"disk_size_gb"`
	Image      string `json:"image,omitempty"`
}

// MarketplaceOrder is one purchase: the guest it created and the price
// snapshot it is billed at.
type MarketplaceOrder struct {
	ID                  string  `json:"id"`
	OfferID             string  `json:"offer_id"`
	OfferTitle          string  `json:"offer_title"`
	NodeID              string  `json:"node_id"`
	BuyerOrganizationID string  `json:"buyer_organization_id"`
	Name                string  `json:"name"`
	VCPUs               int     `json:"vcpus"`
	MemoryMB            int     `json:"memory_mb"`
	DiskGB              int     `json:"disk_gb"`
	Image               string  `json:"image"`
	VMID                string  `json:"vm_id"`
	USDPerVCPUHour      float64 `json:"usd_per_vcpu_hour"`
	USDPerGBEgress      float64 `json:"usd_per_gb_egress"`
	USDPerMigration     float64 `json:"usd_per_migration"`
	TakeRate            float64 `json:"take_rate"`
	Status              string  `json:"status"`
	Error               string  `json:"error"`
	Reviewed            bool    `json:"reviewed"`
	CreatedAt           string  `json:"created_at"`
	StartedAt           *string `json:"started_at"`
	EndedAt             *string `json:"ended_at"`
	VMState             string  `json:"vm_state,omitempty"`
}

// MarketplaceOfferEarnings is one offer's share of an operator's earnings.
type MarketplaceOfferEarnings struct {
	OfferID    string `json:"offer_id"`
	Title      string `json:"title"`
	GrossCents int64  `json:"gross_cents"`
	NetCents   int64  `json:"net_cents"`
	Orders     int    `json:"orders"`
}

// MarketplaceMonthlyEarnings is one calendar month (YYYY-MM) of earnings.
type MarketplaceMonthlyEarnings struct {
	Month      string `json:"month"`
	GrossCents int64  `json:"gross_cents"`
	NetCents   int64  `json:"net_cents"`
}

// MarketplaceEarnings is an operator's money at each stage: on open invoices
// (pending), on paid invoices or accrued payouts (accrued), and paid out.
type MarketplaceEarnings struct {
	PendingCents int64                        `json:"pending_cents"`
	AccruedCents int64                        `json:"accrued_cents"`
	PaidCents    int64                        `json:"paid_cents"`
	ByOffer      []MarketplaceOfferEarnings   `json:"by_offer"`
	Monthly      []MarketplaceMonthlyEarnings `json:"monthly"`
}
