package main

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

	websocketapi "github.com/khryptorgraphics/novacron/backend/api/websocket"
	"github.com/khryptorgraphics/novacron/backend/core/auth"
	core_vm "github.com/khryptorgraphics/novacron/backend/core/vm"
)

const (
	tenantOrgA = "aaaaaaaa-1111-4000-8000-00000000000a"
	tenantOrgB = "bbbbbbbb-1111-4000-8000-00000000000b"
)

// tenantAlertTypes drains what arrives on conn within the window and returns
// "<type>:<title or id>" per message.
func tenantAlertTypes(t *testing.T, conn *websocket.Conn, window time.Duration) []string {
	t.Helper()
	var got []string
	conn.SetReadDeadline(time.Now().Add(window))
	for {
		_, msg, err := conn.ReadMessage()
		if err != nil {
			return got
		}
		var alert websocketapi.AlertMessage
		if err := json.Unmarshal(msg, &alert); err != nil {
			t.Fatalf("parse: %v", err)
		}
		label, _ := alert.Data["title"].(string)
		if label == "" {
			label, _ = alert.Data["id"].(string)
		}
		got = append(got, alert.Type+":"+label)
	}
}

func ackAs(t *testing.T, store *alertStore, id, role, org string) int {
	t.Helper()
	router := mux.NewRouter()
	router.Handle("/monitoring/alerts/{id}/acknowledge", acknowledgeAlertHandler(store)).Methods(http.MethodPost)
	req := httptest.NewRequest(http.MethodPost, "/monitoring/alerts/"+id+"/acknowledge", nil)
	ctx := context.WithValue(req.Context(), "role", role)
	ctx = context.WithValue(ctx, "organization_id", org)
	ctx = context.WithValue(ctx, "user_id", "user-"+role)
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, req.WithContext(ctx))
	return rec.Code
}

func storedAlertTitled(title string) (storedAlert, bool) {
	for _, a := range recentAlerts.list() {
		if a.Data["title"] == title {
			return a, true
		}
	}
	return storedAlert{}, false
}

// M7: a VM's status events and error alerts reach only its own
// organization's /api/ws/alerts clients (and admins); another organization's
// operator cannot acknowledge them, and host alerts are admin-only.
func TestVMEventsAndAlertsStayInTheirOrganization(t *testing.T) {
	logger := logrus.New()
	logger.SetLevel(logrus.ErrorLevel)
	ws := websocketapi.NewWebSocketHandler(nil, nil, logger)
	defer ws.Shutdown()
	authManager := auth.NewSimpleAuthManager("test-secret", nil)
	router := mux.NewRouter()
	ws.RegisterWebSocketRoutes(router, func(required string, next http.HandlerFunc) http.Handler {
		return wsAuthMiddleware(authManager, nil)(requireRoleHandler(required, next))
	})
	server := httptest.NewServer(router)
	defer server.Close()

	dial := func(user, org, role string) *websocket.Conn {
		token := strings.TrimPrefix(signedBearerToken(t, authManager, user, org, role), "Bearer ")
		conn, _, err := dialWSAlerts(t, server.URL, []string{"bearer", token})
		if err != nil {
			t.Fatalf("dial %s: %v", user, err)
		}
		return conn
	}
	connA := dial("11", tenantOrgA, "viewer")
	defer connA.Close()
	connB := dial("12", tenantOrgB, "operator")
	defer connB.Close()
	time.Sleep(50 * time.Millisecond)

	listener := newRealtimeVMListener(ws)
	guest, err := core_vm.NewVM(core_vm.VMConfig{ID: "vm-tenant-a", Name: "tenant-a-vm", Type: core_vm.VMTypeProcess, Command: "/bin/true", OrganizationID: tenantOrgA})
	if err != nil {
		t.Fatal(err)
	}
	guest.SetState(core_vm.StateFailed)
	listener.OnVMEvent(core_vm.VMEvent{Type: core_vm.VMEventError, VM: guest, Message: "process died"})
	hostTitle := "Host disk above 90% on tenancy-test-" + time.Now().Format("150405.000000000")
	publishAndStoreAlert(ws, "security_alert", "high", hostTitle, "disk", "host:node-1", "firing")

	if got := tenantAlertTypes(t, connA, 600*time.Millisecond); strings.Join(got, ",") != "vm_status:vm-tenant-a,security_alert:VM error: tenant-a-vm" {
		t.Fatalf("org A received %v, want its VM's status and error only", got)
	}
	if got := tenantAlertTypes(t, connB, 300*time.Millisecond); len(got) != 0 {
		t.Fatalf("org B received %v, want nothing", got)
	}

	vmAlert, ok := storedAlertTitled("VM error: tenant-a-vm")
	if !ok {
		t.Fatal("VM error alert not stored")
	}
	if code := ackAs(t, recentAlerts, vmAlert.ID, "operator", tenantOrgB); code != http.StatusNotFound {
		t.Fatalf("org B operator acknowledging org A's alert: %d, want 404", code)
	}
	if code := ackAs(t, recentAlerts, vmAlert.ID, "operator", tenantOrgA); code != http.StatusOK {
		t.Fatalf("org A operator acknowledging its own alert: %d, want 200", code)
	}
	hostAlert, ok := storedAlertTitled(hostTitle)
	if !ok {
		t.Fatal("host alert not stored")
	}
	if code := ackAs(t, recentAlerts, hostAlert.ID, "operator", tenantOrgA); code != http.StatusNotFound {
		t.Fatalf("operator acknowledging a host alert: %d, want 404", code)
	}
	if code := ackAs(t, recentAlerts, hostAlert.ID, "admin", ""); code != http.StatusOK {
		t.Fatalf("admin acknowledging a host alert: %d, want 200", code)
	}
}

// M7: GET /monitoring/alerts lists only the caller's organization's VM
// alerts; host and other infrastructure alerts are admin-only.
func TestListAlertsHandlerScopesByOrganization(t *testing.T) {
	store := newAlertStore(10)
	now := time.Now()
	store.add(storedAlert{Type: "security_alert", Data: map[string]interface{}{"title": "a"}, Timestamp: now, audience: alertAudience{tenant: true, org: tenantOrgA}})
	store.add(storedAlert{Type: "security_alert", Data: map[string]interface{}{"title": "b"}, Timestamp: now, audience: alertAudience{tenant: true, org: tenantOrgB}})
	store.add(storedAlert{Type: "security_alert", Data: map[string]interface{}{"title": "unattributed"}, Timestamp: now, audience: alertAudience{tenant: true}})
	store.add(storedAlert{Type: "security_alert", Data: map[string]interface{}{"title": "host"}, Timestamp: now})

	list := func(role, org string) string {
		router := mux.NewRouter()
		router.Handle("/monitoring/alerts", listAlertsHandler(store)).Methods(http.MethodGet)
		req := httptest.NewRequest(http.MethodGet, "/monitoring/alerts", nil)
		ctx := context.WithValue(req.Context(), "role", role)
		ctx = context.WithValue(ctx, "organization_id", org)
		rec := httptest.NewRecorder()
		router.ServeHTTP(rec, req.WithContext(ctx))
		var alerts []storedAlert
		if err := json.Unmarshal(rec.Body.Bytes(), &alerts); err != nil || rec.Code != http.StatusOK {
			t.Fatalf("list as %s/%s: %d %s", role, org, rec.Code, rec.Body)
		}
		var titles []string
		for _, a := range alerts {
			titles = append(titles, a.Data["title"].(string))
		}
		return strings.Join(titles, ",")
	}
	for _, tc := range []struct{ role, org, want string }{
		{"viewer", tenantOrgA, "a"},
		{"operator", strings.ToUpper(tenantOrgB), "b"},
		{"viewer", "default", "unattributed"},
		{"admin", "", "host,unattributed,b,a"},
		{"super-admin", tenantOrgA, "host,unattributed,b,a"},
	} {
		if got := list(tc.role, tc.org); got != tc.want {
			t.Errorf("%s of %q sees %q, want %q", tc.role, tc.org, got, tc.want)
		}
	}
}
