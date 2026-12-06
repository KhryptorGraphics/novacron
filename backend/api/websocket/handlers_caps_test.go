package websocket

import (
	"errors"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/gorilla/mux"
	"github.com/gorilla/websocket"
	"github.com/sirupsen/logrus"
)

// These tests configure the caps through the environment only, so they also
// run (and fail) against a handler without connection caps.

func newCapsServer(t *testing.T) *httptest.Server {
	t.Helper()
	logger := logrus.New()
	logger.SetLevel(logrus.ErrorLevel)
	handler := NewWebSocketHandler(nil, nil, logger)
	t.Cleanup(handler.Shutdown)
	router := mux.NewRouter()
	handler.RegisterWebSocketRoutes(router, identityGuard)
	server := httptest.NewServer(router)
	t.Cleanup(server.Close)
	return server
}

// expectRefused reads the close frame a refused upgrade sends.
func expectRefused(t *testing.T, conn *websocket.Conn, want string) {
	t.Helper()
	conn.SetReadDeadline(time.Now().Add(2 * time.Second))
	_, _, err := conn.ReadMessage()
	var ce *websocket.CloseError
	if !errors.As(err, &ce) || ce.Code != websocket.CloseTryAgainLater || !strings.Contains(ce.Text, want) {
		t.Fatalf("read on refused connection: %v, want close 1013 mentioning %q", err, want)
	}
}

// isOpen reports whether a connection is held: no close frame arrives.
func isOpen(conn *websocket.Conn) bool {
	conn.SetReadDeadline(time.Now().Add(150 * time.Millisecond))
	_, _, err := conn.ReadMessage()
	var ce *websocket.CloseError
	return !errors.As(err, &ce)
}

// LD3: one user cannot hold more than NOVACRON_WS_MAX_CONNECTIONS_PER_USER
// connections, other users are unaffected, and a closed connection gives
// its slot back.
func TestConnectionCapPerUser(t *testing.T) {
	t.Setenv("NOVACRON_WS_MAX_CONNECTIONS_PER_USER", "2")
	t.Setenv("NOVACRON_WS_MAX_CONNECTIONS", "100")
	server := newCapsServer(t)
	const org = "7a1f9c40-2222-4d3e-8b4c-00000000000a"

	first := dialAlertsAs(t, server.URL, "", "viewer", org, "user-a")
	second := dialAlertsAs(t, server.URL, "", "viewer", org, "user-a")
	defer second.Close()
	third := dialAlertsAs(t, server.URL, "", "viewer", org, "user-a")
	defer third.Close()
	expectRefused(t, third, "too many WebSocket connections for this user (limit 2)")

	other := dialAlertsAs(t, server.URL, "", "viewer", org, "user-b")
	defer other.Close()
	if !isOpen(other) {
		t.Fatal("another user's connection was refused")
	}

	first.Close()
	deadline := time.Now().Add(3 * time.Second)
	for {
		again := dialAlertsAs(t, server.URL, "", "viewer", org, "user-a")
		open := isOpen(again)
		if open {
			again.Close()
			break
		}
		again.Close()
		if time.Now().After(deadline) {
			t.Fatal("closing a connection did not release its slot")
		}
		time.Sleep(20 * time.Millisecond)
	}
}

// LD3: the global cap holds across users and endpoints.
func TestConnectionCapTotal(t *testing.T) {
	t.Setenv("NOVACRON_WS_MAX_CONNECTIONS_PER_USER", "10")
	t.Setenv("NOVACRON_WS_MAX_CONNECTIONS", "2")
	server := newCapsServer(t)
	a := dialAlertsAs(t, server.URL, "", "viewer", "", "user-a")
	defer a.Close()
	b := dialAlertsAs(t, server.URL, "", "viewer", "", "user-b")
	defer b.Close()
	wsURL := "ws" + strings.TrimPrefix(server.URL, "http") + "/ws/metrics?interval=1"
	c, _, err := websocket.DefaultDialer.Dial(wsURL, http.Header{"X-Test-Role": {"viewer"}, "X-Test-User": {"user-c"}})
	if err != nil {
		t.Fatalf("dial metrics: %v", err)
	}
	defer c.Close()
	expectRefused(t, c, "server WebSocket connection limit reached (2)")
}
