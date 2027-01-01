package commands

import (
	"bytes"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"reflect"
	"strings"
	"testing"

	"github.com/novacron/cli/pkg/api"
	"github.com/novacron/cli/pkg/service"
)

// marketplaceRequest is the last request the marketplace test server received,
// including its query string (the list filters travel there).
type marketplaceRequest struct {
	Method string
	Path   string
	Query  string
	Body   []byte
}

// startMarketplaceServer starts an API test server that answers every request
// with status/body and records the request it received.
func startMarketplaceServer(t *testing.T, status int, body string) (*httptest.Server, *marketplaceRequest) {
	t.Helper()

	recorded := &marketplaceRequest{}
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		payload, err := io.ReadAll(r.Body)
		if err != nil {
			t.Errorf("failed to read request body: %v", err)
		}
		recorded.Method, recorded.Path, recorded.Query, recorded.Body = r.Method, r.URL.Path, r.URL.RawQuery, payload

		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(status)
		_, _ = io.WriteString(w, body)
	}))
	t.Cleanup(server.Close)

	return server, recorded
}

// runMarketplaceCommand runs `novacron marketplace <args...>` against server
// and returns what the command wrote.
func runMarketplaceCommand(t *testing.T, server *httptest.Server, args ...string) (string, error) {
	t.Helper()

	client, err := api.NewClient(server.URL)
	if err != nil {
		t.Fatalf("api.NewClient: %v", err)
	}

	original := newMarketplaceService
	newMarketplaceService = func() (*service.MarketplaceService, error) {
		return service.NewMarketplaceService(client), nil
	}
	t.Cleanup(func() { newMarketplaceService = original })

	cmd := NewMarketplaceCommand()
	var out bytes.Buffer
	cmd.SetOut(&out)
	cmd.SetErr(&out)
	cmd.SetArgs(args)

	err = cmd.Execute()

	return out.String(), err
}

func assertMarketplaceRequest(t *testing.T, got *marketplaceRequest, method, path, query string) {
	t.Helper()
	if got.Method != method || got.Path != path || got.Query != query {
		t.Errorf("request = %s %s?%s, want %s %s?%s", got.Method, got.Path, got.Query, method, path, query)
	}
}

func TestMarketplaceOffersOutput(t *testing.T) {
	const offers = `{"offers":[
		{"id":"off-1","operator_organization_id":"org-1","operator_name":"Acme","node_id":"node-a",
		 "title":"Fast ARM","description":"","tags":["arm"],"usd_per_vcpu_hour":0.027,
		 "usd_per_gb_egress":0.05,"usd_per_migration":0,"max_vcpus":4,"max_memory_mb":8192,
		 "max_disk_gb":100,"status":"active","created_at":"2026-12-01T00:00:00Z",
		 "updated_at":"2026-12-01T00:00:00Z",
		 "node":{"arch":"arm64","cores":14,"mem_total_mb":16384,"mem_available_mb":8192,
		  "storage_free_gb":500,"reachable":true},
		 "link":{"rtt_ms":0.4,"throughput_bps":100000000},"rating_avg":4.5,"rating_count":2},
		{"id":"off-2","operator_organization_id":"org-2","operator_name":"Beta","node_id":"node-b",
		 "title":"Spare box","description":"","tags":[],"usd_per_vcpu_hour":0.01,
		 "usd_per_gb_egress":0,"usd_per_migration":0,"max_vcpus":2,"max_memory_mb":1024,
		 "max_disk_gb":20,"status":"active","created_at":"2026-12-01T00:00:00Z",
		 "updated_at":"2026-12-01T00:00:00Z","node":null,"link":null,"rating_avg":0,"rating_count":0}
	]}`
	const table = "OFFER ID  TITLE      OPERATOR  NODE    ARCH   VCPU PRICE      MAX SIZE                 MEM FREE  REACHABLE  RATING\n" +
		"off-1     Fast ARM   Acme      node-a  arm64  $0.0270/vCPU-h  4 vCPU, 8192 MB, 100 GB  8.0 GiB   yes        4.5 (2)\n" +
		"off-2     Spare box  Beta      node-b  -      $0.0100/vCPU-h  2 vCPU, 1024 MB, 20 GB   -         -          -\n"

	tests := []struct {
		name      string
		args      []string
		payload   string
		wantQuery string
		want      string
	}{
		{
			name:      "no filters",
			args:      []string{"offers"},
			payload:   offers,
			wantQuery: "limit=500&offset=0",
			want:      table,
		},
		{
			name:      "arch and sort travel as query parameters",
			args:      []string{"offers", "--arch", "arm64", "--sort", "rating"},
			payload:   offers,
			wantQuery: "arch=arm64&limit=500&offset=0&sort=rating",
			want:      table,
		},
		{
			name:      "no offers",
			args:      []string{"offers"},
			payload:   `{"offers":[]}`,
			wantQuery: "limit=500&offset=0",
			want:      "No offers found\n",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			server, recorded := startMarketplaceServer(t, http.StatusOK, tt.payload)

			out, err := runMarketplaceCommand(t, server, tt.args...)
			if err != nil {
				t.Fatalf("marketplace offers: %v", err)
			}

			assertMarketplaceRequest(t, recorded, http.MethodGet, "/api/marketplace/offers", tt.wantQuery)
			if out != tt.want {
				t.Errorf("output =\n%s\nwant\n%s", out, tt.want)
			}
		})
	}
}

const marketplaceOrderJSON = `{"id":"ord-1","offer_id":"off-1","offer_title":"Fast ARM","node_id":"node-a",
	"buyer_organization_id":"org-9","name":"web","vcpus":2,"memory_mb":2048,"disk_gb":10,
	"image":"cirros","vm_id":"vm-7","usd_per_vcpu_hour":0.027,"usd_per_gb_egress":0.05,
	"usd_per_migration":0,"take_rate":0.12,"status":"active","error":"","reviewed":false,
	"created_at":"2026-12-04T10:00:00Z","started_at":"2026-12-04T10:00:05Z","ended_at":null,
	"vm_state":"running"}`

func TestMarketplaceOrderRequest(t *testing.T) {
	tests := []struct {
		name string
		args []string
		want map[string]interface{}
	}{
		{
			name: "without image",
			args: []string{"order", "--offer", "off-1", "--name", "web", "--vcpus", "2", "--memory-mb", "2048", "--disk-gb", "10"},
			want: map[string]interface{}{
				"offer_id": "off-1", "name": "web", "vcpus": float64(2),
				"memory_mb": float64(2048), "disk_size_gb": float64(10),
			},
		},
		{
			name: "with image",
			args: []string{"order", "--offer", "off-1", "--name", "web", "--vcpus", "2", "--memory-mb", "2048", "--disk-gb", "10", "--image", "cirros"},
			want: map[string]interface{}{
				"offer_id": "off-1", "name": "web", "vcpus": float64(2),
				"memory_mb": float64(2048), "disk_size_gb": float64(10), "image": "cirros",
			},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			server, recorded := startMarketplaceServer(t, http.StatusCreated, marketplaceOrderJSON)

			out, err := runMarketplaceCommand(t, server, tt.args...)
			if err != nil {
				t.Fatalf("marketplace order: %v", err)
			}

			assertMarketplaceRequest(t, recorded, http.MethodPost, "/api/marketplace/orders", "")

			body := map[string]interface{}{}
			if err := json.Unmarshal(recorded.Body, &body); err != nil {
				t.Fatalf("request body %q: %v", recorded.Body, err)
			}
			if !reflect.DeepEqual(body, tt.want) {
				t.Errorf("request body = %#v, want %#v", body, tt.want)
			}

			want := "Order ID:    ord-1\n" +
				"Status:      active\n" +
				"Offer:       Fast ARM\n" +
				"Node:        node-a\n" +
				"VM:          vm-7\n" +
				"Size:        2 vCPU, 2048 MB, 10 GB\n" +
				"Price:       $0.0270/vCPU-h\n"
			if out != want {
				t.Errorf("output =\n%s\nwant\n%s", out, want)
			}
		})
	}
}

func TestMarketplaceOrderRejectsBadInput(t *testing.T) {
	tests := []struct {
		name    string
		args    []string
		wantErr string
	}{
		{
			name:    "missing required flags",
			args:    []string{"order", "--offer", "off-1"},
			wantErr: `required flag(s) "disk-gb", "memory-mb", "name", "vcpus" not set`,
		},
		{
			name:    "blank name",
			args:    []string{"order", "--offer", "off-1", "--name", " ", "--vcpus", "1", "--memory-mb", "256", "--disk-gb", "1"},
			wantErr: "--name is required",
		},
		{
			name:    "zero vcpus",
			args:    []string{"order", "--offer", "off-1", "--name", "web", "--vcpus", "0", "--memory-mb", "256", "--disk-gb", "1"},
			wantErr: "--vcpus must be positive",
		},
		{
			name:    "negative disk",
			args:    []string{"order", "--offer", "off-1", "--name", "web", "--vcpus", "1", "--memory-mb", "256", "--disk-gb", "-1"},
			wantErr: "--disk-gb must be positive",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			server, recorded := startMarketplaceServer(t, http.StatusCreated, marketplaceOrderJSON)

			_, err := runMarketplaceCommand(t, server, tt.args...)
			if err == nil {
				t.Fatalf("expected an error containing %q", tt.wantErr)
			}
			if !strings.Contains(err.Error(), tt.wantErr) {
				t.Errorf("error = %q, want it to contain %q", err, tt.wantErr)
			}
			if recorded.Path != "" {
				t.Errorf("unexpected request %s %s with body %s", recorded.Method, recorded.Path, recorded.Body)
			}
		})
	}
}

func TestMarketplaceOrderSurfacesCapacityRefusal(t *testing.T) {
	server, _ := startMarketplaceServer(t, http.StatusConflict, `{"error":"offer node has no capacity"}`)

	_, err := runMarketplaceCommand(t, server,
		"order", "--offer", "off-1", "--name", "web", "--vcpus", "1", "--memory-mb", "256", "--disk-gb", "1")
	if err == nil {
		t.Fatal("expected the 409 to fail the command")
	}
	if !strings.Contains(err.Error(), "offer node has no capacity") {
		t.Errorf("error = %q, want the server's reason", err)
	}
}

func TestMarketplaceOrdersOutput(t *testing.T) {
	const orders = `{"orders":[` + marketplaceOrderJSON + `,
		{"id":"ord-2","offer_id":"off-2","offer_title":"Spare box","node_id":"node-b",
		 "buyer_organization_id":"org-9","name":"batch","vcpus":1,"memory_mb":256,"disk_gb":1,
		 "image":"","vm_id":"","usd_per_vcpu_hour":0.01,"usd_per_gb_egress":0,"usd_per_migration":0,
		 "take_rate":0.12,"status":"failed","error":"create failed","reviewed":false,
		 "created_at":"2026-12-04T11:00:00Z","started_at":null,"ended_at":null,"vm_state":"unreachable"}
	]}`
	const table = "ORDER ID  NAME   OFFER      NODE    SIZE                    STATUS  VM STATE     STARTED\n" +
		"ord-1     web    Fast ARM   node-a  2 vCPU, 2048 MB, 10 GB  active  running      2026-12-04T10:00:05Z\n" +
		"ord-2     batch  Spare box  node-b  1 vCPU, 256 MB, 1 GB    failed  unreachable  -\n"

	tests := []struct {
		name      string
		args      []string
		payload   string
		wantQuery string
		want      string
	}{
		{name: "purchases", args: []string{"orders"}, payload: orders, wantQuery: "limit=500&offset=0", want: table},
		{name: "sales", args: []string{"orders", "--role", "operator"}, payload: orders, wantQuery: "limit=500&offset=0&role=operator", want: table},
		{name: "no orders", args: []string{"orders"}, payload: `{"orders":[]}`, wantQuery: "limit=500&offset=0", want: "No orders found\n"},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			server, recorded := startMarketplaceServer(t, http.StatusOK, tt.payload)

			out, err := runMarketplaceCommand(t, server, tt.args...)
			if err != nil {
				t.Fatalf("marketplace orders: %v", err)
			}

			assertMarketplaceRequest(t, recorded, http.MethodGet, "/api/marketplace/orders", tt.wantQuery)
			if out != tt.want {
				t.Errorf("output =\n%s\nwant\n%s", out, tt.want)
			}
		})
	}
}

func TestMarketplaceCancel(t *testing.T) {
	cancelled := strings.Replace(marketplaceOrderJSON, `"status":"active"`, `"status":"cancelled"`, 1)
	server, recorded := startMarketplaceServer(t, http.StatusOK, cancelled)

	out, err := runMarketplaceCommand(t, server, "cancel", "ord-1")
	if err != nil {
		t.Fatalf("marketplace cancel: %v", err)
	}

	assertMarketplaceRequest(t, recorded, http.MethodPost, "/api/marketplace/orders/ord-1/cancel", "")
	if len(recorded.Body) != 0 {
		t.Errorf("request body = %q, want none", recorded.Body)
	}
	if want := "Order ord-1 cancelled (status cancelled)\n"; out != want {
		t.Errorf("output = %q, want %q", out, want)
	}

	if got := runRootJSON(t, "marketplace", "cancel", "ord-1"); got["id"] != "ord-1" || got["status"] != "cancelled" {
		t.Errorf("cancel -o json = %v", got)
	}
}

func TestMarketplaceCancelSurfacesConflict(t *testing.T) {
	server, _ := startMarketplaceServer(t, http.StatusConflict, `{"error":"order is not active"}`)

	_, err := runMarketplaceCommand(t, server, "cancel", "ord-1")
	if err == nil {
		t.Fatal("expected the 409 to fail the command")
	}
	if !strings.Contains(err.Error(), "order is not active") {
		t.Errorf("error = %q, want the server's reason", err)
	}
}

func TestMarketplaceEarningsOutput(t *testing.T) {
	tests := []struct {
		name    string
		payload string
		want    string
	}{
		{
			name: "offers and months",
			payload: `{"pending_cents":1234,"accrued_cents":880,"paid_cents":100000,
				"by_offer":[{"offer_id":"off-1","title":"Fast ARM","gross_cents":1000,"net_cents":880,"orders":3}],
				"monthly":[{"month":"2026-11","gross_cents":1000,"net_cents":880},
				           {"month":"2026-12","gross_cents":0,"net_cents":0}]}`,
			want: "Pending:     $12.34\n" +
				"Accrued:     $8.80\n" +
				"Paid:        $1000.00\n" +
				"\n" +
				"OFFER ID  TITLE     ORDERS  GROSS   NET\n" +
				"off-1     Fast ARM  3       $10.00  $8.80\n" +
				"\n" +
				"MONTH    GROSS   NET\n" +
				"2026-11  $10.00  $8.80\n" +
				"2026-12  $0.00   $0.00\n",
		},
		{
			name:    "nothing earned",
			payload: `{"pending_cents":0,"accrued_cents":0,"paid_cents":0,"by_offer":[],"monthly":[]}`,
			want: "Pending:     $0.00\n" +
				"Accrued:     $0.00\n" +
				"Paid:        $0.00\n" +
				"\n" +
				"No offer earnings yet\n",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			server, recorded := startMarketplaceServer(t, http.StatusOK, tt.payload)

			out, err := runMarketplaceCommand(t, server, "earnings")
			if err != nil {
				t.Fatalf("marketplace earnings: %v", err)
			}

			assertMarketplaceRequest(t, recorded, http.MethodGet, "/api/marketplace/earnings", "")
			if out != tt.want {
				t.Errorf("output =\n%s\nwant\n%s", out, tt.want)
			}
		})
	}
}

func TestMarketplaceEarningsSurfacesForbidden(t *testing.T) {
	server, _ := startMarketplaceServer(t, http.StatusForbidden, `{"error":"operator role required"}`)

	_, err := runMarketplaceCommand(t, server, "earnings")
	if err == nil {
		t.Fatal("expected the 403 to fail the command")
	}
	if !strings.Contains(err.Error(), "operator role required") {
		t.Errorf("error = %q, want the server's reason", err)
	}
}
