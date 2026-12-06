package main

import (
	"context"
	"database/sql"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"net/http"
	"strconv"
	"strings"
	"time"

	"github.com/gorilla/mux"
	"github.com/khryptorgraphics/novacron/backend/core/netutil"
	core_vm "github.com/khryptorgraphics/novacron/backend/core/vm"
)

// Cross-node usage collection. Each node meters its own guests into its own
// usage_events table (there is no shared catalog database), so an invoice on
// the control-plane node can only be complete if it first pulls the other
// nodes' events. This file is that pull: a node-to-node read endpoint plus a
// collector that imports a peer's events idempotently.
//
// Idempotency is structural, not advisory: an imported row carries
// origin_node_id + origin_event_id, and the partial unique index
// idx_usage_events_origin makes a retried collection insert nothing. The
// collector resumes from the highest origin_event_id it already holds, so a
// crash mid-page costs a re-read, never a double bill.

// collectPageLimit bounds one page of the internal read endpoint.
const collectPageLimit = 5000

// collectedUsageEvent is one usage event on the wire between nodes. It mirrors
// the persisted row minus provenance (the collector adds origin_* itself).
type collectedUsageEvent struct {
	ID             int64                  `json:"id"`
	OrganizationID string                 `json:"organization_id"`
	EventType      string                 `json:"event_type"`
	VMID           string                 `json:"vm_id,omitempty"`
	JobID          string                 `json:"job_id,omitempty"`
	SourceNodeID   string                 `json:"source_node_id,omitempty"`
	TargetNodeID   string                 `json:"target_node_id,omitempty"`
	Quantity       float64                `json:"quantity"`
	Unit           string                 `json:"unit"`
	Metadata       map[string]interface{} `json:"metadata,omitempty"`
	OccurredAt     time.Time              `json:"occurred_at"`
}

// peerCollectResult reports one peer's collection outcome. Skipped counts the
// events refused by validateCollectedEvent; Rejected names the first few.
type peerCollectResult struct {
	Imported int      `json:"imported"`
	Skipped  int      `json:"skipped,omitempty"`
	Rejected []string `json:"rejected,omitempty"`
	Error    string   `json:"error,omitempty"`
}

// maxRejectedReported bounds peerCollectResult.Rejected.
const maxRejectedReported = 20

// collectedEventUnits is every usage event type this fabric records (see the
// recordUsageEvent call sites) with the unit it is recorded in. A peer is
// another machine: anything else it sends is refused rather than billed.
var collectedEventUnits = map[string]string{
	"vcpu_seconds": "vcpu_seconds",
	"job_seconds":  "seconds",
	"egress_bytes": "bytes",
	"migration":    "count",
}

// maxCollectedQuantity bounds one imported event (1e15 bytes is a petabyte;
// 1e15 seconds is millions of years), keeping invoice cents far from int64
// overflow.
const maxCollectedQuantity = 1e15

// validateCollectedEvent refuses an imported event this node would not have
// recorded itself: an unknown event type or unit, a quantity that is not a
// finite positive number within bounds (a negative one would break
// invoices.total_cents >= 0 and abort invoice generation), a malformed VM or
// job id, or a missing id or timestamp.
func validateCollectedEvent(ev collectedUsageEvent) error {
	unit, known := collectedEventUnits[ev.EventType]
	switch {
	case ev.ID <= 0:
		return fmt.Errorf("event id %d is not positive", ev.ID)
	case !known:
		return fmt.Errorf("unknown event type %q", ev.EventType)
	case ev.Unit != unit:
		return fmt.Errorf("unit %q is not %q for %s", ev.Unit, unit, ev.EventType)
	case math.IsNaN(ev.Quantity) || math.IsInf(ev.Quantity, 0) || ev.Quantity <= 0 || ev.Quantity > maxCollectedQuantity:
		return fmt.Errorf("quantity %v is not a positive finite number up to %g", ev.Quantity, float64(maxCollectedQuantity))
	case ev.VMID != "" && !isUUID(ev.VMID):
		return fmt.Errorf("vm_id is not a uuid")
	case ev.JobID != "" && !isUUID(ev.JobID):
		return fmt.Errorf("job_id is not a uuid")
	case ev.OccurredAt.IsZero():
		return fmt.Errorf("occurred_at is missing")
	}
	return nil
}

// registerBillingInternalRoutes mounts the node-to-node usage read endpoint on
// the root (off-JWT) router, gated by the shared internal secret.
func registerBillingInternalRoutes(root *mux.Router, db *sql.DB) {
	root.HandleFunc("/internal/billing/usage", func(w http.ResponseWriter, r *http.Request) {
		if !internalSecretOK(r) {
			writeJSONError(w, http.StatusForbidden, "forbidden")
			return
		}
		if db == nil {
			writeJSONError(w, http.StatusServiceUnavailable, "no database")
			return
		}
		after := int64(0)
		if v, err := strconv.ParseInt(r.URL.Query().Get("after"), 10, 64); err == nil && v > 0 {
			after = v
		}
		limit := collectPageLimit
		if v, err := strconv.Atoi(r.URL.Query().Get("limit")); err == nil && v > 0 && v < limit {
			limit = v
		}

		rows, err := db.QueryContext(r.Context(), `
			SELECT id, organization_id, event_type,
			       COALESCE(vm_id::text,''), COALESCE(job_id::text,''),
			       COALESCE(source_node_id,''), COALESCE(target_node_id,''),
			       quantity, unit, metadata, occurred_at
			FROM usage_events
			WHERE origin_node_id IS NULL AND id > $1
			ORDER BY id
			LIMIT $2`, after, limit)
		if err != nil {
			writeJSONError(w, http.StatusInternalServerError, "usage query failed")
			return
		}
		defer rows.Close()

		events := make([]collectedUsageEvent, 0)
		nextAfter := after
		for rows.Next() {
			var ev collectedUsageEvent
			var meta []byte
			var org string
			if err := rows.Scan(&ev.ID, &org, &ev.EventType, &ev.VMID, &ev.JobID,
				&ev.SourceNodeID, &ev.TargetNodeID, &ev.Quantity, &ev.Unit, &meta, &ev.OccurredAt); err != nil {
				writeJSONError(w, http.StatusInternalServerError, "usage scan failed")
				return
			}
			ev.OrganizationID = org
			_ = json.Unmarshal(meta, &ev.Metadata)
			if ev.ID > nextAfter {
				nextAfter = ev.ID
			}
			events = append(events, ev)
		}
		if err := rows.Err(); err != nil {
			writeJSONError(w, http.StatusInternalServerError, "usage read failed")
			return
		}
		writeJSON(w, http.StatusOK, map[string]interface{}{
			"node_id":    selfNodeID(),
			"events":     events,
			"next_after": nextAfter,
		})
	}).Methods(http.MethodGet)
}

// resolveImportedOrg maps an imported event onto an organization this node can
// actually write. A marketplace guest's usage belongs to the order's buyer (the
// peer that runs it stamps its own default org), so an event whose VM is an
// order on this node is attributed to that buyer first. Otherwise: the event's
// own organization when this node's directory knows it, else the default org.
// A peer may bill an org this node has never seen, and
// usage_events.organization_id is a foreign key, so an unknown id must not fail
// the import.
func resolveImportedOrg(ctx context.Context, db *sql.DB, ev collectedUsageEvent) string {
	if db == nil {
		return defaultOrganizationID
	}
	if ev.VMID != "" {
		var buyer string
		if err := db.QueryRowContext(ctx,
			`SELECT buyer_organization_id::text FROM marketplace_orders WHERE vm_id = NULLIF($1,'')::uuid ORDER BY created_at DESC LIMIT 1`,
			ev.VMID).Scan(&buyer); err == nil && buyer != "" {
			return buyer
		}
	}
	if ev.OrganizationID == "" {
		return defaultOrganizationID
	}
	var exists bool
	if err := db.QueryRowContext(ctx,
		`SELECT EXISTS(SELECT 1 FROM organizations WHERE id = NULLIF($1,'')::uuid)`,
		ev.OrganizationID).Scan(&exists); err != nil || !exists {
		return defaultOrganizationID
	}
	return ev.OrganizationID
}

// importCollectedEvent writes one imported event with its provenance. The
// partial-unique ON CONFLICT target matches idx_usage_events_origin so a retried
// page inserts nothing. Returns rows actually inserted (0 for a duplicate).
func importCollectedEvent(ctx context.Context, db *sql.DB, nodeID string, ev collectedUsageEvent) (int64, error) {
	org := resolveImportedOrg(ctx, db, ev)
	meta, _ := json.Marshal(ev.Metadata)
	res, err := db.ExecContext(ctx, `
		INSERT INTO usage_events
			(organization_id, event_type, vm_id, job_id, source_node_id, target_node_id,
			 quantity, unit, metadata, occurred_at, origin_node_id, origin_event_id)
		VALUES
			($1, $2, NULLIF($3,'')::uuid, NULLIF($4,'')::uuid, NULLIF($5,''), NULLIF($6,''),
			 $7, $8, $9, $10, $11, $12)
		ON CONFLICT (origin_node_id, origin_event_id) WHERE origin_node_id IS NOT NULL DO NOTHING
	`, org, ev.EventType, ev.VMID, ev.JobID, ev.SourceNodeID, ev.TargetNodeID,
		ev.Quantity, ev.Unit, meta, ev.OccurredAt, nodeID, ev.ID)
	if err != nil {
		return 0, err
	}
	return res.RowsAffected()
}

// fetchPeerUsagePage reads one page from a peer's internal endpoint.
func fetchPeerUsagePage(ctx context.Context, nodeID, addr string, after int64) ([]collectedUsageEvent, int64, error) {
	if addr == "" {
		return nil, 0, fmt.Errorf("no address for node %q", nodeID)
	}
	secret, ok := nodeCredential(nodeID)
	if !ok {
		return nil, 0, fmt.Errorf("no credential for node %q", nodeID)
	}
	url := netutil.PeerURL(addr, "/internal/billing/usage?after="+strconv.FormatInt(after, 10)+"&limit="+strconv.Itoa(collectPageLimit))
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, url, nil)
	if err != nil {
		return nil, 0, err
	}
	req.Header.Set("X-Migration-Secret", secret)
	resp, err := netutil.PeerHTTPClient().Do(req)
	if err != nil {
		return nil, 0, fmt.Errorf("fetch usage from %s: %w", addr, err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		b, _ := io.ReadAll(io.LimitReader(resp.Body, 512))
		return nil, 0, fmt.Errorf("fetch usage from %s: %s: %s", addr, resp.Status, strings.TrimSpace(string(b)))
	}
	var page struct {
		NodeID    string                `json:"node_id"`
		Events    []collectedUsageEvent `json:"events"`
		NextAfter int64                 `json:"next_after"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&page); err != nil {
		return nil, 0, fmt.Errorf("decode usage page from %s: %w", addr, err)
	}
	return page.Events, page.NextAfter, nil
}

// collectPeerUsage pulls every peer's locally-produced usage events into this
// node's table. One peer failing (unreachable, forbidden, misconfigured) does
// not stop the others: each result is reported independently.
func collectPeerUsage(ctx context.Context, db *sql.DB, peers map[string]string) map[string]peerCollectResult {
	out := make(map[string]peerCollectResult, len(peers))
	for nodeID, addr := range peers {
		res := peerCollectResult{}

		var after int64
		if err := db.QueryRowContext(ctx,
			`SELECT COALESCE(MAX(origin_event_id), 0) FROM usage_events WHERE origin_node_id = $1`,
			nodeID).Scan(&after); err != nil {
			res.Error = fmt.Sprintf("read collection cursor: %v", err)
			out[nodeID] = res
			continue
		}

		for {
			events, nextAfter, err := fetchPeerUsagePage(ctx, nodeID, addr, after)
			if err != nil {
				if res.Error == "" {
					res.Error = err.Error()
				}
				break
			}
			for _, ev := range events {
				if err := validateCollectedEvent(ev); err != nil {
					res.Skipped++
					if len(res.Rejected) < maxRejectedReported {
						res.Rejected = append(res.Rejected, fmt.Sprintf("event %d: %v", ev.ID, err))
					}
					continue
				}
				n, err := importCollectedEvent(ctx, db, nodeID, ev)
				if err != nil {
					if res.Error == "" {
						res.Error = fmt.Sprintf("import event %d: %v", ev.ID, err)
					}
					break
				}
				res.Imported += int(n)
			}
			if len(events) < collectPageLimit {
				break
			}
			if nextAfter <= after {
				// The peer kept handing back a full page without advancing;
				// stop rather than spin.
				break
			}
			after = nextAfter
		}
		out[nodeID] = res
	}
	return out
}

// registerBillingCollectRoutes mounts the admin-only collection trigger on the
// authenticated API router.
func registerBillingCollectRoutes(apiRouter *mux.Router, db *sql.DB, vmManager *core_vm.VMManager) {
	apiRouter.HandleFunc("/billing/usage/collect", func(w http.ResponseWriter, r *http.Request) {
		if !hasAnyRole(r.Context(), "admin", "super-admin") {
			writeJSONError(w, http.StatusForbidden, "admin role required")
			return
		}
		if db == nil {
			writeJSONError(w, http.StatusServiceUnavailable, "no database")
			return
		}
		peers := map[string]string{}
		if vmManager != nil {
			peers = vmManager.MigrationPeers()
		}
		delete(peers, selfNodeID())
		results := collectPeerUsage(r.Context(), db, peers)
		writeJSON(w, http.StatusOK, results)
	}).Methods(http.MethodPost)
}
