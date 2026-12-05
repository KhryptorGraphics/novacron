package service

import (
	"context"
	"fmt"
	"net/url"

	"github.com/novacron/cli/pkg/api"
)

// marketplaceBase is the prefix of every marketplace route.
const marketplaceBase = "/api/marketplace"

// MarketplaceService talks to the compute marketplace API: offers of capacity
// on fabric nodes, orders that buy a KVM guest on one, and operator earnings.
type MarketplaceService struct {
	client *api.Client
}

// NewMarketplaceService creates a new marketplace service
func NewMarketplaceService(client *api.Client) *MarketplaceService {
	return &MarketplaceService{client: client}
}

// ListOffers returns the active offers of active operators, narrowed and
// ordered by the filter.
func (s *MarketplaceService) ListOffers(ctx context.Context, filter api.MarketplaceOfferFilter) ([]api.MarketplaceOffer, error) {
	query := url.Values{}
	if filter.Arch != "" {
		query.Set("arch", filter.Arch)
	}
	if filter.Sort != "" {
		query.Set("sort", filter.Sort)
	}

	var out struct {
		Offers []api.MarketplaceOffer `json:"offers"`
	}
	if err := s.client.Get(ctx, withQuery(marketplaceBase+"/offers", query), &out); err != nil {
		return nil, fmt.Errorf("failed to list offers: %w", err)
	}

	return out.Offers, nil
}

// CreateOrder buys a KVM guest on an offer. The call returns once the guest
// has been created and started on the offer's node.
func (s *MarketplaceService) CreateOrder(ctx context.Context, req api.MarketplaceOrderRequest) (*api.MarketplaceOrder, error) {
	var out api.MarketplaceOrder
	if err := s.client.Post(ctx, marketplaceBase+"/orders", req, &out); err != nil {
		return nil, fmt.Errorf("failed to create order: %w", err)
	}

	return &out, nil
}

// ListOrders returns the caller's purchases (role "buyer" or empty) or the
// orders placed on the caller's offers (role "operator"), each with its live
// VM state.
func (s *MarketplaceService) ListOrders(ctx context.Context, role string) ([]api.MarketplaceOrder, error) {
	query := url.Values{}
	if role != "" {
		query.Set("role", role)
	}

	var out struct {
		Orders []api.MarketplaceOrder `json:"orders"`
	}
	if err := s.client.Get(ctx, withQuery(marketplaceBase+"/orders", query), &out); err != nil {
		return nil, fmt.Errorf("failed to list orders: %w", err)
	}

	return out.Orders, nil
}

// CancelOrder deletes an active order's guest and ends the order.
func (s *MarketplaceService) CancelOrder(ctx context.Context, id string) (*api.MarketplaceOrder, error) {
	var out api.MarketplaceOrder
	if err := s.client.Post(ctx, marketplaceBase+"/orders/"+url.PathEscape(id)+"/cancel", nil, &out); err != nil {
		return nil, fmt.Errorf("failed to cancel order: %w", err)
	}

	return &out, nil
}

// Earnings returns the caller's operator earnings: pending, accrued and paid
// totals, per-offer figures and the last twelve months.
func (s *MarketplaceService) Earnings(ctx context.Context) (*api.MarketplaceEarnings, error) {
	var out api.MarketplaceEarnings
	if err := s.client.Get(ctx, marketplaceBase+"/earnings", &out); err != nil {
		return nil, fmt.Errorf("failed to fetch earnings: %w", err)
	}

	return &out, nil
}

// withQuery appends an encoded query string when there is one.
func withQuery(path string, query url.Values) string {
	if len(query) == 0 {
		return path
	}
	return path + "?" + query.Encode()
}
