package service

import (
	"context"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/novacron/cli/pkg/api"
)

// startPagedServer answers a paged list at path from items, honouring limit
// and offset exactly as the api-server does, and records every query.
func startPagedServer(t *testing.T, path, key string, items []string, pageCap int) (*api.Client, *[]string) {
	t.Helper()

	var queries []string
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != path {
			http.NotFound(w, r)
			return
		}
		queries = append(queries, r.URL.RawQuery)
		var limit, offset int
		_, _ = fmt.Sscan(r.URL.Query().Get("limit"), &limit)
		_, _ = fmt.Sscan(r.URL.Query().Get("offset"), &offset)
		// The test server pages at pageCap regardless of limit, so two pages
		// come back without needing 1000+ fixtures.
		if pageCap < limit {
			limit = pageCap
		}
		end := offset + limit
		if end > len(items) {
			end = len(items)
		}
		page := items[offset:end]
		w.Header().Set("Content-Type", "application/json")
		_, _ = fmt.Fprintf(w, `{%q:[%s],"limit":%d,"offset":%d,"has_more":%t}`,
			key, strings.Join(page, ","), limit, offset, end < len(items))
	}))
	t.Cleanup(server.Close)

	client, err := api.NewClient(server.URL)
	if err != nil {
		t.Fatal(err)
	}
	return client, &queries
}

func TestListsReadEveryPage(t *testing.T) {
	ctx := context.Background()
	items := func(n int) []string {
		out := make([]string, n)
		for i := range out {
			out[i] = fmt.Sprintf(`{"id":"item-%d"}`, i)
		}
		return out
	}

	tests := []struct {
		name      string
		path, key string
		limit     int
		extra     string // query parameters the call adds besides limit/offset
		list      func(*api.Client) ([]string, error)
	}{
		{
			name: "vms", path: "/api/v1/vms", key: "vms", limit: vmPageLimit,
			list: func(c *api.Client) ([]string, error) {
				vms, err := NewVMService(c).List(ctx)
				ids := make([]string, len(vms))
				for i, vm := range vms {
					ids[i] = vm.ID
				}
				return ids, err
			},
		},
		{
			name: "offers", path: "/api/marketplace/offers", key: "offers", limit: listPageLimit, extra: "arch=arm64&",
			list: func(c *api.Client) ([]string, error) {
				offers, err := NewMarketplaceService(c).ListOffers(ctx, api.MarketplaceOfferFilter{Arch: "arm64"})
				ids := make([]string, len(offers))
				for i, o := range offers {
					ids[i] = o.ID
				}
				return ids, err
			},
		},
		{
			name: "orders", path: "/api/marketplace/orders", key: "orders", limit: listPageLimit,
			list: func(c *api.Client) ([]string, error) {
				orders, err := NewMarketplaceService(c).ListOrders(ctx, "")
				ids := make([]string, len(orders))
				for i, o := range orders {
					ids[i] = o.ID
				}
				return ids, err
			},
		},
		{
			name: "invoices", path: "/api/billing/invoices", key: "invoices", limit: listPageLimit,
			list: func(c *api.Client) ([]string, error) {
				invoices, err := NewFabricService(c).ListInvoices(ctx, "", "")
				ids := make([]string, len(invoices))
				for i, inv := range invoices {
					ids[i] = inv.ID
				}
				return ids, err
			},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			client, queries := startPagedServer(t, tt.path, tt.key, items(5), 3)

			ids, err := tt.list(client)
			if err != nil {
				t.Fatal(err)
			}
			if len(ids) != 5 || ids[0] != "item-0" || ids[3] != "item-3" || ids[4] != "item-4" {
				t.Fatalf("ids = %v, want item-0..item-4 from both pages", ids)
			}
			want := []string{
				fmt.Sprintf("%slimit=%d&offset=0", tt.extra, tt.limit),
				fmt.Sprintf("%slimit=%d&offset=3", tt.extra, tt.limit),
			}
			if len(*queries) != 2 || (*queries)[0] != want[0] || (*queries)[1] != want[1] {
				t.Fatalf("queries = %q, want %q", *queries, want)
			}
		})
	}
}

func TestListStopsOnEmptyPage(t *testing.T) {
	// A server that claims has_more on an empty page must not loop forever.
	calls := 0
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls++
		_, _ = fmt.Fprint(w, `{"vms":[],"limit":1000,"offset":0,"has_more":true}`)
	}))
	t.Cleanup(server.Close)
	client, err := api.NewClient(server.URL)
	if err != nil {
		t.Fatal(err)
	}

	vms, err := NewVMService(client).List(context.Background())
	if err != nil || len(vms) != 0 || calls != 1 {
		t.Fatalf("vms=%v err=%v calls=%d, want empty after one call", vms, err, calls)
	}
}
