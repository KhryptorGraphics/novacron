package main

import (
	"context"
	"testing"
	"time"

	"github.com/khryptorgraphics/novacron/backend/core/audit"
)

// TestAuditRetentionEnv: the default, the 24h floor, zero for "keep forever".
func TestAuditRetentionEnv(t *testing.T) {
	for raw, want := range map[string]time.Duration{
		"":        365 * 24 * time.Hour,
		"forever": 365 * 24 * time.Hour,
		"0":       0,
		"12h":     24 * time.Hour,
		"2160h":   2160 * time.Hour,
	} {
		t.Setenv("NOVACRON_AUDIT_RETENTION", raw)
		if got := auditRetention(); got != want {
			t.Errorf("%q: %s, want %s", raw, got, want)
		}
	}
}

// TestAuditRetentionAgainstPostgres: the retention loop deletes trail events
// older than the retention and keeps recent ones, incidents and
// acknowledgements.
func TestAuditRetentionAgainstPostgres(t *testing.T) {
	db := openTestDB(t)
	t.Setenv("NOVACRON_AUDIT_RETENTION", "720h")
	logger := audit.NewAuditLogger(audit.NewDatabaseAuditStorage(db), nil, nil)
	old := time.Now().Add(-31 * 24 * time.Hour)
	for _, event := range []struct {
		resource  string
		eventType audit.AuditEventType
		at        time.Time
	}{
		{"old-trail", audit.EventConfigChange, old},
		{"old-incident", "MANUAL_SECURITY_INCIDENT", old},
		{"old-ack", "SECURITY_EVENT_ACKNOWLEDGE", old},
		{"recent-trail", audit.EventConfigChange, time.Now().Add(-29 * 24 * time.Hour)},
	} {
		if err := logger.LogEvent(context.Background(), &audit.AuditEvent{Resource: event.resource, EventType: event.eventType,
			Timestamp: event.at, Action: audit.ActionRead, Result: audit.ResultSuccess}); err != nil {
			t.Fatalf("log %s: %v", event.resource, err)
		}
	}

	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan struct{})
	go func() {
		defer close(done)
		runAuditRetention(ctx, db)
	}()
	defer func() {
		cancel()
		<-done
	}()

	const want = "old-ack,old-incident,recent-trail"
	var kept string
	for deadline := time.Now().Add(5 * time.Second); kept != want; time.Sleep(10 * time.Millisecond) {
		if err := db.QueryRow(`SELECT string_agg(resource_type, ',' ORDER BY resource_type) FROM audit_logs`).Scan(&kept); err != nil {
			t.Fatal(err)
		}
		if time.Now().After(deadline) {
			t.Fatalf("audit_logs holds %q, want %q", kept, want)
		}
	}
}
