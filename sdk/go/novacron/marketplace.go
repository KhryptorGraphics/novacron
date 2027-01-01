package novacron

import (
	"context"
	"net/http"
	"net/url"
	"strconv"
)

const marketplaceBase = "/api/marketplace"

// Operator is an organization that sells capacity on its fabric nodes.
type Operator struct {
	OrganizationID  string `json:"organization_id"`
	DisplayName     string `json:"display_name"`
	Description     string `json:"description"`
	ContactEmail    string `json:"contact_email"`
	StripeAccountID string `json:"stripe_account_id"`
	Status          string `json:"status"`
	CreatedAt       string `json:"created_at"`
	UpdatedAt       string `json:"updated_at"`
}

// OperatorProfile is the body of RegisterOperator. DisplayName is required.
type OperatorProfile struct {
	DisplayName     string `json:"display_name"`
	Description     string `json:"description,omitempty"`
	ContactEmail    string `json:"contact_email,omitempty"`
	StripeAccountID string `json:"stripe_account_id,omitempty"`
}

// Offer is capacity sold on one fabric node. Node and Link are nil when the
// node reports no capacity or the link is unmeasured.
type Offer struct {
	ID                     string     `json:"id"`
	OperatorOrganizationID string     `json:"operator_organization_id"`
	OperatorName           string     `json:"operator_name"`
	NodeID                 string     `json:"node_id"`
	Title                  string     `json:"title"`
	Description            string     `json:"description"`
	Tags                   []string   `json:"tags"`
	USDPerVCPUHour         float64    `json:"usd_per_vcpu_hour"`
	USDPerGBEgress         float64    `json:"usd_per_gb_egress"`
	USDPerMigration        float64    `json:"usd_per_migration"`
	MaxVCPUs               int        `json:"max_vcpus"`
	MaxMemoryMB            int        `json:"max_memory_mb"`
	MaxDiskGB              int        `json:"max_disk_gb"`
	Status                 string     `json:"status"`
	CreatedAt              string     `json:"created_at"`
	UpdatedAt              string     `json:"updated_at"`
	Node                   *OfferNode `json:"node"`
	Link                   *OfferLink `json:"link"`
	RatingAvg              float64    `json:"rating_avg"`
	RatingCount            int        `json:"rating_count"`
	Reviews                []Review   `json:"reviews,omitempty"`
}

// OfferNode is the live capacity of an offer's node.
type OfferNode struct {
	Arch           string `json:"arch"`
	Cores          int    `json:"cores"`
	MemTotalMB     int64  `json:"mem_total_mb"`
	MemAvailableMB int64  `json:"mem_available_mb"`
	StorageFreeGB  int64  `json:"storage_free_gb"`
	Reachable      bool   `json:"reachable"`
}

// OfferLink is the measured link to an offer's node; a half that was not
// measured is nil.
type OfferLink struct {
	RTTMS         *float64 `json:"rtt_ms,omitempty"`
	ThroughputBps *float64 `json:"throughput_bps,omitempty"`
}

// Review is one buyer's rating of an offer.
type Review struct {
	Rating    int    `json:"rating"`
	Comment   string `json:"comment"`
	CreatedAt string `json:"created_at"`
}

// OfferFilter narrows ListOffers; zero fields are not sent. Sort is "price"
// (default), "rating" or "capacity".
type OfferFilter struct {
	Query       string
	Arch        string
	Tag         string
	MinVCPUs    int
	MinMemoryMB int
	MaxPrice    float64
	Sort        string
	// Mine lists the caller's own offers in every status.
	Mine bool
}

// OrderRequest buys a KVM guest on an offer. Image is a file name from
// ListImages on the offer's node; empty boots a blank disk.
type OrderRequest struct {
	OfferID    string `json:"offer_id"`
	Name       string `json:"name"`
	VCPUs      int    `json:"vcpus"`
	MemoryMB   int    `json:"memory_mb"`
	DiskSizeGB int    `json:"disk_size_gb"`
	Image      string `json:"image,omitempty"`
}

// Order is one purchase: the guest it created and the price snapshot it is
// billed at.
type Order struct {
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

// Earnings is an operator's money at each stage, in US cents.
type Earnings struct {
	PendingCents int64 `json:"pending_cents"`
	AccruedCents int64 `json:"accrued_cents"`
	PaidCents    int64 `json:"paid_cents"`
	ByOffer      []struct {
		OfferID    string `json:"offer_id"`
		Title      string `json:"title"`
		GrossCents int64  `json:"gross_cents"`
		NetCents   int64  `json:"net_cents"`
		Orders     int    `json:"orders"`
	} `json:"by_offer"`
	Monthly []struct {
		Month      string `json:"month"`
		GrossCents int64  `json:"gross_cents"`
		NetCents   int64  `json:"net_cents"`
	} `json:"monthly"`
}

// RegisterOperator registers the caller's organization as a marketplace
// operator (operator role required).
func (c *Client) RegisterOperator(ctx context.Context, profile OperatorProfile) (*Operator, error) {
	var out Operator
	if _, err := c.do(ctx, http.MethodPost, marketplaceBase+"/operators", nil, profile, &out, nil); err != nil {
		return nil, err
	}
	return &out, nil
}

// GetMyOperator returns the caller's operator profile; IsNotFound(err) when
// the organization is not registered.
func (c *Client) GetMyOperator(ctx context.Context) (*Operator, error) {
	var out Operator
	if _, err := c.do(ctx, http.MethodGet, marketplaceBase+"/operators/me", nil, nil, &out, nil); err != nil {
		return nil, err
	}
	return &out, nil
}

// ListOffers returns every active offer of active operators, reading every page.
func (c *Client) ListOffers(ctx context.Context, f OfferFilter) ([]Offer, error) {
	query := url.Values{}
	set := func(k, v string) {
		if v != "" {
			query.Set(k, v)
		}
	}
	set("q", f.Query)
	set("arch", f.Arch)
	set("tag", f.Tag)
	set("sort", f.Sort)
	if f.MinVCPUs > 0 {
		query.Set("min_vcpus", strconv.Itoa(f.MinVCPUs))
	}
	if f.MinMemoryMB > 0 {
		query.Set("min_memory_mb", strconv.Itoa(f.MinMemoryMB))
	}
	if f.MaxPrice > 0 {
		query.Set("max_price", strconv.FormatFloat(f.MaxPrice, 'f', -1, 64))
	}
	if f.Mine {
		query.Set("mine", "1")
	}
	return listAll[Offer](ctx, c, marketplaceBase+"/offers", query, "offers", listPageLimit)
}

// GetOffer returns one offer with its newest reviews.
func (c *Client) GetOffer(ctx context.Context, id string) (*Offer, error) {
	var out Offer
	if _, err := c.do(ctx, http.MethodGet, marketplaceBase+"/offers/"+escape(id), nil, nil, &out, nil); err != nil {
		return nil, err
	}
	return &out, nil
}

// CreateOrder buys a guest; it returns once the guest is created and started
// on the offer's node. Use a context deadline of a few minutes.
func (c *Client) CreateOrder(ctx context.Context, req OrderRequest) (*Order, error) {
	var out Order
	if _, err := c.do(ctx, http.MethodPost, marketplaceBase+"/orders", nil, req, &out, nil); err != nil {
		return nil, err
	}
	return &out, nil
}

// ListOrders returns the caller's purchases (role "" or "buyer") or the
// orders placed on the caller's offers (role "operator").
func (c *Client) ListOrders(ctx context.Context, role string) ([]Order, error) {
	query := url.Values{}
	if role != "" {
		query.Set("role", role)
	}
	return listAll[Order](ctx, c, marketplaceBase+"/orders", query, "orders", listPageLimit)
}

// GetOrder returns one order with its live VM state.
func (c *Client) GetOrder(ctx context.Context, id string) (*Order, error) {
	var out Order
	if _, err := c.do(ctx, http.MethodGet, marketplaceBase+"/orders/"+escape(id), nil, nil, &out, nil); err != nil {
		return nil, err
	}
	return &out, nil
}

// CancelOrder deletes an active order's guest and ends the order.
func (c *Client) CancelOrder(ctx context.Context, id string) (*Order, error) {
	var out Order
	if _, err := c.do(ctx, http.MethodPost, marketplaceBase+"/orders/"+escape(id)+"/cancel", nil, nil, &out, nil); err != nil {
		return nil, err
	}
	return &out, nil
}

// GetEarnings returns the caller's operator earnings.
func (c *Client) GetEarnings(ctx context.Context) (*Earnings, error) {
	var out Earnings
	if _, err := c.do(ctx, http.MethodGet, marketplaceBase+"/earnings", nil, nil, &out, nil); err != nil {
		return nil, err
	}
	return &out, nil
}
