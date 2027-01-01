//go:build !novacron_enhanced && !novacron_improved && !novacron_multicloud && !novacron_production && !novacron_real_backend && !novacron_secure && !novacron_working && !novacron_simple_api

package main

import (
	"context"
	"database/sql"
	"log"
	"os"
	"strings"
	"time"

	securityapi "github.com/khryptorgraphics/novacron/backend/api/security"
	"github.com/khryptorgraphics/novacron/backend/core/audit"
)

const (
	defaultAuditRetention = 365 * 24 * time.Hour
	minAuditRetention     = 24 * time.Hour
	auditPruneEvery       = time.Hour
	auditPruneBatch       = 10000
)

// auditRetention reads NOVACRON_AUDIT_RETENTION as a Go duration. Unset or
// unparsable gives 365 days; zero (or less) keeps events forever, returned as
// 0; other values under 24h give 24h.
func auditRetention() time.Duration {
	raw := strings.TrimSpace(os.Getenv("NOVACRON_AUDIT_RETENTION"))
	if raw == "" {
		return defaultAuditRetention
	}
	d, err := time.ParseDuration(raw)
	if err != nil {
		log.Printf("audit: NOVACRON_AUDIT_RETENTION=%q is not a duration; using %s", raw, defaultAuditRetention)
		return defaultAuditRetention
	}
	if d <= 0 {
		return 0
	}
	return max(d, minAuditRetention)
}

// runAuditRetention deletes audit events older than the retention, at once and
// then hourly, until ctx ends. Incidents and acknowledgements are kept.
func runAuditRetention(ctx context.Context, db *sql.DB) {
	retention := auditRetention()
	if retention == 0 {
		return
	}
	storage := audit.NewDatabaseAuditStorage(db)
	ticker := time.NewTicker(auditPruneEvery)
	defer ticker.Stop()
	for {
		pruned, err := storage.Prune(ctx, time.Now().Add(-retention), auditPruneBatch, securityapi.RetainedAuditEventTypes()...)
		if err != nil && ctx.Err() == nil {
			log.Printf("audit: prune of events older than %s failed: %v", retention, err)
		}
		if pruned > 0 {
			log.Printf("audit: pruned %d events older than %s", pruned, retention)
		}
		select {
		case <-ctx.Done():
			return
		case <-ticker.C:
		}
	}
}
