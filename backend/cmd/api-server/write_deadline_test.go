package main

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"
)

// TestSlowHandlerOutlivesServerWriteTimeout is the regression test for
// novacron-bw42: the server-wide WRITE_TIMEOUT used to be shorter than the
// handlers' own contexts, so a slow create was killed mid-flight and the
// client got an empty reply instead of a JSON answer.
func TestSlowHandlerOutlivesServerWriteTimeout(t *testing.T) {
	// "extended": the handler raises its own write deadline and the client
	// gets the full body even though the server-wide deadline expired long
	// before the handler finished.
	t.Run("extended", func(t *testing.T) {
		srv := newWriteDeadlineTestServer(t, func(w http.ResponseWriter) {
			extendWriteDeadline(w, time.Second)
			time.Sleep(600 * time.Millisecond)
			_ = json.NewEncoder(w).Encode(map[string]bool{"ok": true})
		})
		defer srv.Close()

		status, body, err := getWithin(srv.URL, 5*time.Second)
		if err != nil {
			t.Fatalf("request: %v", err)
		}
		if status != http.StatusOK {
			t.Fatalf("status = %d, want 200", status)
		}
		if strings.TrimSpace(body) != `{"ok":true}` {
			t.Fatalf("body = %q, want the handler's JSON", body)
		}
	})

	// "not extended": the same handler without the call dies on the
	// server-wide deadline, which is exactly the old bug.
	t.Run("not extended", func(t *testing.T) {
		srv := newWriteDeadlineTestServer(t, func(w http.ResponseWriter) {
			time.Sleep(600 * time.Millisecond)
			_ = json.NewEncoder(w).Encode(map[string]bool{"ok": true})
		})
		defer srv.Close()

		if _, _, err := getWithin(srv.URL, 5*time.Second); err == nil {
			t.Fatal("expected the connection to die on the write deadline, got a clean reply")
		}
	})
}

// newWriteDeadlineTestServer starts an unstarted server whose WriteTimeout is
// far shorter than the handler's work, so the deadline is the only thing that
// can cut the reply.
func newWriteDeadlineTestServer(t *testing.T, work func(http.ResponseWriter)) *httptest.Server {
	t.Helper()
	srv := httptest.NewUnstartedServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		work(w)
	}))
	srv.Config.WriteTimeout = 200 * time.Millisecond
	srv.Start()
	return srv
}

func getWithin(url string, timeout time.Duration) (int, string, error) {
	client := &http.Client{Timeout: timeout}
	ctx, cancel := context.WithTimeout(context.Background(), timeout)
	defer cancel()
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, url, nil)
	if err != nil {
		return 0, "", err
	}
	resp, err := client.Do(req)
	if err != nil {
		return 0, "", err
	}
	defer resp.Body.Close()
	b, err := io.ReadAll(resp.Body)
	if err != nil {
		return resp.StatusCode, "", err
	}
	return resp.StatusCode, string(b), nil
}

// TestVMCreateTimeoutEnv pins the knob's contract: the env override is used
// verbatim when it parses, and anything unusable falls back to 60s.
func TestVMCreateTimeoutEnv(t *testing.T) {
	t.Setenv("NOVACRON_VM_CREATE_TIMEOUT", "")
	if got := vmCreateTimeout(); got != 60*time.Second {
		t.Fatalf("unset: %v, want 60s", got)
	}
	t.Setenv("NOVACRON_VM_CREATE_TIMEOUT", "90s")
	if got := vmCreateTimeout(); got != 90*time.Second {
		t.Fatalf("90s: %v, want 90s", got)
	}
	t.Setenv("NOVACRON_VM_CREATE_TIMEOUT", "garbage")
	if got := vmCreateTimeout(); got != 60*time.Second {
		t.Fatalf("garbage: %v, want 60s", got)
	}
	t.Setenv("NOVACRON_VM_CREATE_TIMEOUT", "-5s")
	if got := vmCreateTimeout(); got != 60*time.Second {
		t.Fatalf("negative: %v, want 60s", got)
	}
}
