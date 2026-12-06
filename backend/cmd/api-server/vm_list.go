package main

import (
	"database/sql"
	"fmt"
	"net/http"
	"strings"
	"time"

	core_vm "github.com/khryptorgraphics/novacron/backend/core/vm"
)

// VM list paging: ?limit= (default 100, max 1000; out of range 400) and
// ?offset=. Unbounded, the admin list of a few thousand VMs pinned the DB pool
// and starved every other route (PerfDrills).
const (
	vmListDefaultLimit = 100
	vmListMaxLimit     = 1000
)

// VM list statements. The tenant variants are served by idx_vms_org_created
// (organization_id, created_at DESC) with an incremental sort on id; id makes
// the order total so offset pages neither repeat nor skip rows that share a
// created_at.
const (
	vmListColumns     = `SELECT id, name, state, node_id, organization_id, cpu_cores, memory_mb, disk_gb, created_at, updated_at FROM vms`
	vmListOrder       = ` ORDER BY created_at DESC, id DESC`
	sqlListVMsAll     = vmListColumns + vmListOrder + ` LIMIT $1 OFFSET $2`
	sqlListVMsOrg     = vmListColumns + ` WHERE organization_id = $1` + vmListOrder + ` LIMIT $2 OFFSET $3`
	sqlListVMsNullOrg = vmListColumns + ` WHERE organization_id IS NULL` + vmListOrder + ` LIMIT $1 OFFSET $2`
)

// vmListStates are the vm_state enum values (migration 000001) ?state= accepts.
var vmListStates = map[string]bool{"running": true, "stopped": true, "paused": true, "migrating": true, "error": true}

// vmListMaxQuery bounds ?q=.
const vmListMaxQuery = 100

// likeEscaper escapes LIKE metacharacters so ?q= matches literally.
var likeEscaper = strings.NewReplacer(`\`, `\\`, `%`, `\%`, `_`, `\_`)

// vmListQuery builds the scoped, filtered, paged list statement. Without
// filters it is exactly sqlListVMsAll / sqlListVMsOrg / sqlListVMsNullOrg.
// state filters on the stored state; q matches a case-insensitive substring
// of the name.
func vmListQuery(isAdmin bool, scopeOrg, state, q string, limit, offset int) (string, []interface{}) {
	var where []string
	var args []interface{}
	switch {
	case isAdmin:
	case scopeOrg != "":
		args = append(args, scopeOrg)
		where = append(where, fmt.Sprintf("organization_id = $%d", len(args)))
	default:
		where = append(where, "organization_id IS NULL")
	}
	if state != "" {
		args = append(args, state)
		where = append(where, fmt.Sprintf("state = $%d", len(args)))
	}
	if q != "" {
		args = append(args, "%"+likeEscaper.Replace(q)+"%")
		where = append(where, fmt.Sprintf(`name ILIKE $%d ESCAPE '\'`, len(args)))
	}
	query := vmListColumns
	if len(where) > 0 {
		query += " WHERE " + strings.Join(where, " AND ")
	}
	args = append(args, limit+1, offset)
	query += vmListOrder + fmt.Sprintf(" LIMIT $%d OFFSET $%d", len(args)-1, len(args))
	return query, args
}

type vmListItem struct {
	ID             string  `json:"id"`
	Name           string  `json:"name"`
	State          string  `json:"state"`
	Status         string  `json:"status"`
	VCPUs          int     `json:"vcpus"`
	MemoryMB       int     `json:"memory_mb"`
	DiskGB         int     `json:"disk_gb"`
	NodeID         *string `json:"node_id"`
	OrganizationID *string `json:"organization_id"`
	CreatedAt      string  `json:"created_at"`
	UpdatedAt      string  `json:"updated_at"`
}

func nullStringPtr(v sql.NullString) *string {
	if !v.Valid {
		return nil
	}
	return &v.String
}

// listVMsHandler answers GET /vms: {"vms":[...], "limit", "offset",
// "has_more"}, newest first, optionally filtered by ?state= and ?q=. Admin/super-admin roles see every VM; everyone
// else is scoped by requireOrgScope, and VMs outside the caller's scope are
// invisible, not denied. A claim-less (legacy) caller sees only rows whose
// organization_id is NULL, never another org's.
func listVMsHandler(db *sql.DB, vmManager *core_vm.VMManager) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		limit, offset, ok := listPage(w, r, vmListDefaultLimit, vmListMaxLimit)
		if !ok {
			return
		}
		state := strings.TrimSpace(r.URL.Query().Get("state"))
		if state != "" && !vmListStates[state] {
			writeJSONError(w, http.StatusBadRequest, "state must be one of running, stopped, paused, migrating, error")
			return
		}
		q := strings.TrimSpace(r.URL.Query().Get("q"))
		if len(q) > vmListMaxQuery {
			writeJSONError(w, http.StatusBadRequest, fmt.Sprintf("q must be at most %d bytes", vmListMaxQuery))
			return
		}
		scopeOrg, isAdmin, _ := requireOrgScope(r.Context(), nil, "")
		query, args := vmListQuery(isAdmin, scopeOrg, state, q, limit, offset)
		rows, err := db.QueryContext(r.Context(), query, args...)
		if err != nil {
			writeJSONError(w, http.StatusInternalServerError, "failed to query VMs")
			return
		}
		defer rows.Close()

		vms := make([]vmListItem, 0, limit)
		hasMore := false
		for rows.Next() {
			if len(vms) == limit {
				hasMore = true
				break
			}
			var v vmListItem
			var nodeID, orgID sql.NullString
			var createdAt, updatedAt time.Time
			if err := rows.Scan(&v.ID, &v.Name, &v.State, &nodeID, &orgID, &v.VCPUs, &v.MemoryMB, &v.DiskGB, &createdAt, &updatedAt); err != nil {
				writeJSONError(w, http.StatusInternalServerError, "failed to read VMs")
				return
			}
			// Reconcile DB metadata with the manager's live runtime state.
			v.State = liveVMState(vmManager, v.ID, v.State)
			v.Status = v.State
			v.NodeID = nullStringPtr(nodeID)
			v.OrganizationID = nullStringPtr(orgID)
			v.CreatedAt = createdAt.Format(time.RFC3339)
			v.UpdatedAt = updatedAt.Format(time.RFC3339)
			vms = append(vms, v)
		}
		if err := rows.Err(); err != nil {
			writeJSONError(w, http.StatusInternalServerError, "failed to read VMs")
			return
		}
		writeJSON(w, http.StatusOK, pageBody("vms", vms, limit, offset, hasMore))
	}
}

// /monitoring/vms statements: one page of VMs, each joined to its newest
// vm_metrics sample (idx_vm_metrics_vm_timestamp), in one round trip. The
// page itself is the same scoped, ordered slice GET /vms serves.
const (
	monitoringVMsSelect = `SELECT v.id, v.name, v.state, m.cpu_usage, m.memory_percent FROM (SELECT id, name, state, created_at FROM vms`
	monitoringVMsJoin   = `) v LEFT JOIN LATERAL (SELECT cpu_usage, memory_percent FROM vm_metrics WHERE vm_id = v.id ORDER BY timestamp DESC LIMIT 1) m ON true ORDER BY v.created_at DESC, v.id DESC`
	sqlMonitoringVMsAll     = monitoringVMsSelect + vmListOrder + ` LIMIT $1 OFFSET $2` + monitoringVMsJoin
	sqlMonitoringVMsOrg     = monitoringVMsSelect + ` WHERE organization_id = $1` + vmListOrder + ` LIMIT $2 OFFSET $3` + monitoringVMsJoin
	sqlMonitoringVMsNullOrg = monitoringVMsSelect + ` WHERE organization_id IS NULL` + vmListOrder + ` LIMIT $1 OFFSET $2` + monitoringVMsJoin
)

type monitoringVM struct {
	VMID        string   `json:"vmId"`
	Name        string   `json:"name"`
	Status      string   `json:"status"`
	CPUUsage    *float64 `json:"cpuUsage,omitempty"`
	MemoryUsage *float64 `json:"memoryUsage,omitempty"`
}

// monitoringVMsHandler answers GET /monitoring/vms: {"vms":[...], "limit",
// "offset", "has_more"}, paged and org-scoped exactly like GET /vms. Metric
// fields are omitted when no sample has been recorded, rather than serving a
// fabricated placeholder value.
func monitoringVMsHandler(db *sql.DB) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		limit, offset, ok := listPage(w, r, vmListDefaultLimit, vmListMaxLimit)
		if !ok {
			return
		}
		scopeOrg, isAdmin, _ := requireOrgScope(r.Context(), nil, "")
		var rows *sql.Rows
		var err error
		switch {
		case isAdmin:
			rows, err = db.QueryContext(r.Context(), sqlMonitoringVMsAll, limit+1, offset)
		case scopeOrg != "":
			rows, err = db.QueryContext(r.Context(), sqlMonitoringVMsOrg, scopeOrg, limit+1, offset)
		default:
			rows, err = db.QueryContext(r.Context(), sqlMonitoringVMsNullOrg, limit+1, offset)
		}
		if err != nil {
			writeJSONError(w, http.StatusInternalServerError, "failed to query VMs")
			return
		}
		defer rows.Close()

		vms := make([]monitoringVM, 0, limit)
		hasMore := false
		for rows.Next() {
			if len(vms) == limit {
				hasMore = true
				break
			}
			var v monitoringVM
			var cpu, mem sql.NullFloat64
			if err := rows.Scan(&v.VMID, &v.Name, &v.Status, &cpu, &mem); err != nil {
				writeJSONError(w, http.StatusInternalServerError, "failed to read VMs")
				return
			}
			if cpu.Valid {
				v.CPUUsage = &cpu.Float64
			}
			if mem.Valid {
				v.MemoryUsage = &mem.Float64
			}
			vms = append(vms, v)
		}
		if err := rows.Err(); err != nil {
			writeJSONError(w, http.StatusInternalServerError, "failed to read VMs")
			return
		}
		writeJSON(w, http.StatusOK, pageBody("vms", vms, limit, offset, hasMore))
	}
}
