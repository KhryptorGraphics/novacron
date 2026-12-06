package websocket

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/gorilla/mux"
	"github.com/gorilla/websocket"
	"github.com/sirupsen/logrus"

	"github.com/khryptorgraphics/novacron/backend/core/vm"
)

const (
	orgA = "7a1f9c40-2222-4d3e-8b4c-00000000000a"
	orgB = "7a1f9c40-2222-4d3e-8b4c-00000000000b"
)

func newTenancyServer(t *testing.T) (*WebSocketHandler, *httptest.Server) {
	t.Helper()
	logger := logrus.New()
	logger.SetLevel(logrus.ErrorLevel)
	handler := NewWebSocketHandler(nil, nil, logger)
	t.Cleanup(handler.Shutdown)
	router := mux.NewRouter()
	handler.RegisterWebSocketRoutes(router, identityGuard)
	server := httptest.NewServer(router)
	t.Cleanup(server.Close)
	return handler, server
}

// readTitles drains every message that arrives within the window and
// returns data.title (or data.id for vm_status) of each.
func readTitles(t *testing.T, conn *websocket.Conn, window time.Duration) []string {
	t.Helper()
	var got []string
	conn.SetReadDeadline(time.Now().Add(window))
	for {
		_, msg, err := conn.ReadMessage()
		if err != nil {
			return got
		}
		var alert AlertMessage
		if err := json.Unmarshal(msg, &alert); err != nil {
			t.Fatalf("parse alert: %v", err)
		}
		if strings.Contains(string(msg), "organization") {
			t.Fatalf("audience leaked into the wire format: %s", msg)
		}
		if title, ok := alert.Data["title"].(string); ok {
			got = append(got, title)
		} else {
			got = append(got, alert.Type+":"+alert.Data["id"].(string))
		}
	}
}

// M7: a VM event or VM alert reaches only its own organization's clients
// (and admins); infrastructure alerts reach admins only.
func TestAlertsDeliveredOnlyToTheirOrganization(t *testing.T) {
	handler, server := newTenancyServer(t)
	connA := dialAlertsAs(t, server.URL, "", "viewer", orgA, "user-a")
	defer connA.Close()
	connB := dialAlertsAs(t, server.URL, "", "operator", orgB, "user-b")
	defer connB.Close()
	connAdmin := dialAlertsAs(t, server.URL, "", "admin", orgB, "user-admin")
	defer connAdmin.Close()
	time.Sleep(50 * time.Millisecond)

	handler.PublishAlert(AlertMessage{Type: "security_alert", Data: map[string]interface{}{"title": "VM error: a-vm"}, Timestamp: time.Now(),
		TenantScoped: true, OrganizationID: orgA})
	handler.PublishVMStatus(VMStatusMessage{ID: "vm-a", Name: "a-vm", Status: "running", TenantScoped: true, OrganizationID: orgA})
	handler.PublishAlert(AlertMessage{Type: "security_alert", Data: map[string]interface{}{"title": "host disk"}, Timestamp: time.Now()})

	if got := readTitles(t, connA, 500*time.Millisecond); strings.Join(got, ",") != "VM error: a-vm,vm_status:vm-a" {
		t.Fatalf("org A client got %v, want its VM error and VM status only", got)
	}
	if got := readTitles(t, connB, 300*time.Millisecond); len(got) != 0 {
		t.Fatalf("org B client got %v, want nothing", got)
	}
	if got := readTitles(t, connAdmin, 300*time.Millisecond); strings.Join(got, ",") != "VM error: a-vm,vm_status:vm-a,host disk" {
		t.Fatalf("admin got %v, want every alert", got)
	}
}

type fakeVMLookup struct{ vm *vm.VM }

func (f fakeVMLookup) GetVM(string) (*vm.VM, error) { return f.vm, nil }

type fakeConsole struct{}

func (fakeConsole) CreateConsoleSession(context.Context, string) (string, error) { return "s1", nil }
func (fakeConsole) SendInput(context.Context, string, string) error              { return nil }
func (fakeConsole) StreamOutput(ctx context.Context, _ string, _ chan<- string) {
	<-ctx.Done()
}

// A console connection to another organization's VM is answered 404 before
// the upgrade, like a missing VM.
func TestConsoleRefusesOtherOrganizationsVM(t *testing.T) {
	guest, err := vm.NewVM(vm.VMConfig{ID: "vm-b", Name: "vm-b", Type: vm.VMTypeProcess, Command: "/bin/true", OrganizationID: orgB})
	if err != nil {
		t.Fatal(err)
	}
	guest.SetState(vm.StateRunning)
	logger := logrus.New()
	logger.SetLevel(logrus.ErrorLevel)
	handler := NewWebSocketHandler(fakeVMLookup{guest}, fakeConsole{}, logger)
	defer handler.Shutdown()
	router := mux.NewRouter()
	handler.RegisterWebSocketRoutes(router, identityGuard)
	server := httptest.NewServer(router)
	defer server.Close()

	dial := func(role, org string) (int, *websocket.Conn) {
		wsURL := "ws" + strings.TrimPrefix(server.URL, "http") + "/ws/console/vm-b"
		conn, resp, _ := websocket.DefaultDialer.Dial(wsURL, http.Header{"X-Test-Role": {role}, "X-Test-Org": {org}, "X-Test-User": {"u-" + role}})
		return resp.StatusCode, conn
	}
	if code, _ := dial("operator", orgA); code != http.StatusNotFound {
		t.Fatalf("other org operator: %d, want 404", code)
	}
	for _, tc := range []struct{ role, org string }{{"operator", orgB}, {"admin", orgA}} {
		code, conn := dial(tc.role, tc.org)
		if code != http.StatusSwitchingProtocols {
			t.Fatalf("%s of %s: %d, want 101", tc.role, tc.org, code)
		}
		conn.Close()
	}
}

func TestConnectionLimitsFromEnv(t *testing.T) {
	t.Setenv("NOVACRON_WS_MAX_CONNECTIONS_PER_USER", "")
	t.Setenv("NOVACRON_WS_MAX_CONNECTIONS", "")
	if got := connectionLimitsFromEnv(); got != (ConnectionLimits{PerUser: defaultMaxConnsPerUser, Total: defaultMaxConnsTotal}) {
		t.Fatalf("defaults %+v", got)
	}
	t.Setenv("NOVACRON_WS_MAX_CONNECTIONS_PER_USER", "5")
	t.Setenv("NOVACRON_WS_MAX_CONNECTIONS", "garbage")
	if got := connectionLimitsFromEnv(); got != (ConnectionLimits{PerUser: 5, Total: defaultMaxConnsTotal}) {
		t.Fatalf("env %+v", got)
	}
	t.Setenv("NOVACRON_WS_MAX_CONNECTIONS", "0")
	if got := connectionLimitsFromEnv(); got.Total != defaultMaxConnsTotal {
		t.Fatalf("zero total %+v", got)
	}
}
