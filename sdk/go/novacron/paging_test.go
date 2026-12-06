package novacron

import (
	"context"
	"fmt"
	"net/http"
	"strings"
	"sync"
	"testing"
)

// pagedHandler serves items as a paged list under key, honouring offset but
// capping each page at pageCap so two pages come back from a few fixtures.
// It records every query it was asked.
func pagedHandler(key string, items []string, pageCap int, mu *sync.Mutex, queries *[]string) func(http.ResponseWriter, *http.Request, []byte) {
	return func(w http.ResponseWriter, r *http.Request, _ []byte) {
		mu.Lock()
		*queries = append(*queries, r.URL.RawQuery)
		mu.Unlock()
		var limit, offset int
		_, _ = fmt.Sscan(r.URL.Query().Get("limit"), &limit)
		_, _ = fmt.Sscan(r.URL.Query().Get("offset"), &offset)
		if pageCap < limit {
			limit = pageCap
		}
		end := offset + limit
		if end > len(items) {
			end = len(items)
		}
		_, _ = fmt.Fprintf(w, `{%q:[%s],"limit":%d,"offset":%d,"has_more":%t}`,
			key, strings.Join(items[offset:end], ","), limit, offset, end < len(items))
	}
}

func TestListsReadEveryPage(t *testing.T) {
	ctx := context.Background()
	fixtures := make([]string, 5)
	for i := range fixtures {
		fixtures[i] = fmt.Sprintf(`{"id":"item-%d"}`, i)
	}

	tests := []struct {
		name, route, key string
		limit            int
		extra            string
		list             func(*Client) ([]string, error)
	}{
		{"vms", "GET /api/v1/vms", "vms", vmPageLimit, "", func(c *Client) ([]string, error) {
			vms, err := c.ListVMs(ctx)
			ids := []string{}
			for _, v := range vms {
				ids = append(ids, v.ID)
			}
			return ids, err
		}},
		{"offers", "GET /api/marketplace/offers", "offers", listPageLimit, "arch=x86_64&", func(c *Client) ([]string, error) {
			offers, err := c.ListOffers(ctx, OfferFilter{Arch: "x86_64"})
			ids := []string{}
			for _, o := range offers {
				ids = append(ids, o.ID)
			}
			return ids, err
		}},
		{"orders", "GET /api/marketplace/orders", "orders", listPageLimit, "", func(c *Client) ([]string, error) {
			orders, err := c.ListOrders(ctx, "")
			ids := []string{}
			for _, o := range orders {
				ids = append(ids, o.ID)
			}
			return ids, err
		}},
		{"invoices", "GET /api/billing/invoices", "invoices", listPageLimit, "", func(c *Client) ([]string, error) {
			invoices, err := c.ListInvoices(ctx, "", "")
			ids := []string{}
			for _, inv := range invoices {
				ids = append(ids, inv.ID)
			}
			return ids, err
		}},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			rec, c := newRecorder(t)
			var mu sync.Mutex
			var queries []string
			rec.mu.Lock()
			rec.handlers[tt.route] = pagedHandler(tt.key, fixtures, 3, &mu, &queries)
			rec.mu.Unlock()

			ids, err := tt.list(c)
			if err != nil {
				t.Fatal(err)
			}
			if got := strings.Join(ids, ","); got != "item-0,item-1,item-2,item-3,item-4" {
				t.Fatalf("ids = %s, want both pages", got)
			}
			want := []string{
				fmt.Sprintf("%slimit=%d&offset=0", tt.extra, tt.limit),
				fmt.Sprintf("%slimit=%d&offset=3", tt.extra, tt.limit),
			}
			if len(queries) != 2 || queries[0] != want[0] || queries[1] != want[1] {
				t.Fatalf("queries = %q, want %q", queries, want)
			}
		})
	}
}

func TestListVMsStopsOnEmptyPage(t *testing.T) {
	rec, c := newRecorder(t)
	rec.on("GET /api/v1/vms", 200, `{"vms":[],"limit":1000,"offset":0,"has_more":true}`)

	vms, err := c.ListVMs(context.Background())
	if err != nil || vms == nil || len(vms) != 0 {
		t.Fatalf("vms = %#v, %v; want an empty, non-nil slice", vms, err)
	}
}
