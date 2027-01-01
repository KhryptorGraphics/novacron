//go:build !novacron_enhanced && !novacron_improved && !novacron_multicloud && !novacron_production && !novacron_real_backend && !novacron_secure && !novacron_working && !novacron_simple_api

package main

// Networks catalog (novacron-ed7). A catalog network is a NovaCron-managed
// Linux bridge on this node (backend/core/network/provision): creating one
// inserts the networks row and provisions the bridge in one step, deleting
// one removes both. KVM guests created with network_id (POST /vms) get their
// primary NIC bridged onto it, recorded in vms.network_id, which blocks
// deleting a network that still has VMs.
//
// Tenancy (000024_networks_tenancy): every network belongs to one
// organization; an admin may mark it shared. A VM attaches only to a network
// of its own organization or a shared one, and the catalog lists only those
// to non-admins (admins see every network). Networks that existed before
// 000024 belong to the default organization and are not shared.
//
//	GET    /networks       any authenticated caller (own org's + shared)
//	POST   /networks       admin / super-admin
//	GET    /networks/{id}  any authenticated caller (404 outside the scope)
//	PATCH  /networks/{id}  admin / super-admin ({"shared": bool})
//	DELETE /networks/{id}  admin / super-admin
//
// The catalog is node-local: each node's database lists the bridges of that
// node, so a VM on a catalog network is always placed on this node.

import (
	"context"
	"database/sql"
	"encoding/json"
	"errors"
	"fmt"
	"log"
	"net/http"
	"os"
	"regexp"
	"strings"
	"time"

	"github.com/google/uuid"
	"github.com/gorilla/mux"
	"github.com/khryptorgraphics/novacron/backend/core/network/provision"
	"github.com/lib/pq"
)

// networkNameRE: 1-63 characters, letters/digits/'.'/'_'/'-', starting with a
// letter or digit (mirrors the networks_name_format CHECK in 000018).
var networkNameRE = regexp.MustCompile(`^[A-Za-z0-9][A-Za-z0-9._-]{0,62}$`)

// hostNetworkTimeout bounds the host-side rollback/reconcile calls that must
// run even when the request context is already gone.
const hostNetworkTimeout = 30 * time.Second

// newNetworkProvisioner builds this node's provisioner from the environment:
//
//	NOVACRON_NETWORK_UPLINK       host interface VLAN networks are tagged onto
//	                              (unset: VLAN networks are refused)
//	NOVACRON_QEMU_BRIDGE_ACL_DIR  qemu-bridge-helper config dir kept in sync
//	                              (default /etc/qemu; "none" = the operator
//	                              manages bridge.conf, e.g. "allow all")
func newNetworkProvisioner() provision.Provisioner {
	p := &provision.Linux{Uplink: strings.TrimSpace(os.Getenv("NOVACRON_NETWORK_UPLINK"))}
	switch dir := strings.TrimSpace(os.Getenv("NOVACRON_QEMU_BRIDGE_ACL_DIR")); dir {
	case "none":
	case "":
		p.ACL = &provision.BridgeACL{Dir: "/etc/qemu"}
	default:
		p.ACL = &provision.BridgeACL{Dir: dir}
	}
	return p
}

func registerNetworkRoutes(router *mux.Router, db *sql.DB, prov provision.Provisioner) {
	adminOnly := requireAnyRole("admin", "super-admin")
	router.HandleFunc("/networks", listNetworksHandler(db)).Methods(http.MethodGet)
	router.Handle("/networks", adminOnly(createNetworkHandler(db, prov))).Methods(http.MethodPost)
	router.HandleFunc("/networks/{id}", getNetworkHandler(db)).Methods(http.MethodGet)
	router.Handle("/networks/{id}", adminOnly(updateNetworkSharingHandler(db))).Methods(http.MethodPatch)
	router.Handle("/networks/{id}", adminOnly(deleteNetworkHandler(db, prov))).Methods(http.MethodDelete)
}

type networkRecord struct {
	ID, Name, Bridge, CIDR string
	Gateway, CreatedBy     sql.NullString
	VLANID                 sql.NullInt64
	MTU                    int
	OrganizationID         string
	Shared                 bool
	CreatedAt, UpdatedAt   time.Time
	VMCount                int64
}

type rowScanner interface {
	Scan(dest ...interface{}) error
}

func scanNetwork(row rowScanner) (networkRecord, error) {
	var n networkRecord
	err := row.Scan(&n.ID, &n.Name, &n.Bridge, &n.CIDR, &n.Gateway, &n.VLANID, &n.MTU, &n.OrganizationID, &n.Shared, &n.CreatedBy, &n.CreatedAt, &n.UpdatedAt, &n.VMCount)
	return n, err
}

func (n networkRecord) JSON() map[string]interface{} {
	var vlan interface{}
	if n.VLANID.Valid {
		vlan = n.VLANID.Int64
	}
	return map[string]interface{}{
		"id":              n.ID,
		"name":            n.Name,
		"bridge":          n.Bridge,
		"cidr":            n.CIDR,
		"gateway":         nullableString(n.Gateway),
		"vlan_id":         vlan,
		"mtu":             n.MTU,
		"organization_id": n.OrganizationID,
		"shared":          n.Shared,
		"created_by":      nullableString(n.CreatedBy),
		"vm_count":        n.VMCount,
		"created_at":      n.CreatedAt.UTC().Format(time.RFC3339),
		"updated_at":      n.UpdatedAt.UTC().Format(time.RFC3339),
	}
}

// spec rebuilds the host-side description of a stored network.
func (n networkRecord) spec() (provision.Spec, error) {
	return provision.NewSpec(n.ID, n.CIDR, n.Gateway.String, int(n.VLANID.Int64), n.MTU)
}

// Network catalog statements per tenancy scope (see requireOrgScope). The
// SELECT list is the one scanNetwork reads, ending in vm_count. Admins see
// every network and count every VM on it; everyone else sees the shared
// networks plus those of their own organization ($1 in the org variants) and
// counts only their own organization's VMs, so the catalog never reveals
// another org's footprint. A claim-less or legacy caller sees only shared
// networks (a network always has an owning organization, so there is no
// unattributed network to match) and counts only unattributed VMs.
const (
	sqlListNetworksAll = `SELECT n.id, n.name, n.bridge, n.cidr::text, host(n.gateway), n.vlan_id, n.mtu, n.organization_id::text, n.shared, n.created_by, n.created_at, n.updated_at,
		(SELECT count(*) FROM vms v WHERE v.network_id = n.id)
		FROM networks n ORDER BY n.created_at DESC, n.name`
	sqlListNetworksOrg = `SELECT n.id, n.name, n.bridge, n.cidr::text, host(n.gateway), n.vlan_id, n.mtu, n.organization_id::text, n.shared, n.created_by, n.created_at, n.updated_at,
		(SELECT count(*) FROM vms v WHERE v.network_id = n.id AND v.organization_id = $1)
		FROM networks n WHERE (n.shared OR n.organization_id = $1) ORDER BY n.created_at DESC, n.name`
	sqlListNetworksNullOrg = `SELECT n.id, n.name, n.bridge, n.cidr::text, host(n.gateway), n.vlan_id, n.mtu, n.organization_id::text, n.shared, n.created_by, n.created_at, n.updated_at,
		(SELECT count(*) FROM vms v WHERE v.network_id = n.id AND v.organization_id IS NULL)
		FROM networks n WHERE n.shared ORDER BY n.created_at DESC, n.name`
	sqlGetNetworkAll = `SELECT n.id, n.name, n.bridge, n.cidr::text, host(n.gateway), n.vlan_id, n.mtu, n.organization_id::text, n.shared, n.created_by, n.created_at, n.updated_at,
		(SELECT count(*) FROM vms v WHERE v.network_id = n.id)
		FROM networks n WHERE n.id = $1`
	sqlGetNetworkOrg = `SELECT n.id, n.name, n.bridge, n.cidr::text, host(n.gateway), n.vlan_id, n.mtu, n.organization_id::text, n.shared, n.created_by, n.created_at, n.updated_at,
		(SELECT count(*) FROM vms v WHERE v.network_id = n.id AND v.organization_id = $2)
		FROM networks n WHERE n.id = $1 AND (n.shared OR n.organization_id = $2)`
	sqlGetNetworkNullOrg = `SELECT n.id, n.name, n.bridge, n.cidr::text, host(n.gateway), n.vlan_id, n.mtu, n.organization_id::text, n.shared, n.created_by, n.created_at, n.updated_at,
		(SELECT count(*) FROM vms v WHERE v.network_id = n.id AND v.organization_id IS NULL)
		FROM networks n WHERE n.id = $1 AND n.shared`
	// sqlLockNetworkCounted locks one network for a sharing change; vm_count
	// counts every VM on it.
	sqlLockNetworkCounted = `SELECT n.id, n.name, n.bridge, n.cidr::text, host(n.gateway), n.vlan_id, n.mtu, n.organization_id::text, n.shared, n.created_by, n.created_at, n.updated_at,
		(SELECT count(*) FROM vms v WHERE v.network_id = n.id)
		FROM networks n WHERE n.id = $1 FOR UPDATE`
	// sqlLockNetwork locks one network for deletion; vm_count is not needed.
	sqlLockNetwork = `SELECT n.id, n.name, n.bridge, n.cidr::text, host(n.gateway), n.vlan_id, n.mtu, n.organization_id::text, n.shared, n.created_by, n.created_at, n.updated_at, 0
		FROM networks n WHERE n.id = $1 FOR UPDATE`
	sqlAllNetworksForReconcile = `SELECT n.id, n.name, n.bridge, n.cidr::text, host(n.gateway), n.vlan_id, n.mtu, n.organization_id::text, n.shared, n.created_by, n.created_at, n.updated_at, 0
		FROM networks n ORDER BY n.created_at`
)

func listNetworksHandler(db *sql.DB) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		scopeOrg, isAdmin, _ := requireOrgScope(r.Context(), nil, "")
		var rows *sql.Rows
		var err error
		switch {
		case isAdmin:
			rows, err = db.QueryContext(r.Context(), sqlListNetworksAll)
		case scopeOrg != "":
			rows, err = db.QueryContext(r.Context(), sqlListNetworksOrg, scopeOrg)
		default:
			rows, err = db.QueryContext(r.Context(), sqlListNetworksNullOrg)
		}
		if err != nil {
			writeJSONError(w, http.StatusInternalServerError, "failed to query networks")
			return
		}
		defer rows.Close()
		networks := make([]map[string]interface{}, 0)
		for rows.Next() {
			n, err := scanNetwork(rows)
			if err != nil {
				writeJSONError(w, http.StatusInternalServerError, "failed to read networks")
				return
			}
			networks = append(networks, n.JSON())
		}
		if err := rows.Err(); err != nil {
			writeJSONError(w, http.StatusInternalServerError, "failed to read networks")
			return
		}
		writeJSON(w, http.StatusOK, networks)
	}
}

func getNetworkHandler(db *sql.DB) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		id, ok := networkIDParam(r)
		if !ok {
			writeJSONError(w, http.StatusNotFound, "network not found")
			return
		}
		scopeOrg, isAdmin, _ := requireOrgScope(r.Context(), nil, "")
		var row *sql.Row
		switch {
		case isAdmin:
			row = db.QueryRowContext(r.Context(), sqlGetNetworkAll, id)
		case scopeOrg != "":
			row = db.QueryRowContext(r.Context(), sqlGetNetworkOrg, id, scopeOrg)
		default:
			row = db.QueryRowContext(r.Context(), sqlGetNetworkNullOrg, id)
		}
		n, err := scanNetwork(row)
		if errors.Is(err, sql.ErrNoRows) {
			writeJSONError(w, http.StatusNotFound, "network not found")
			return
		}
		if err != nil {
			writeJSONError(w, http.StatusInternalServerError, "failed to query network")
			return
		}
		writeJSON(w, http.StatusOK, n.JSON())
	}
}

// networkIDParam returns the canonical form of the {id} path variable; a
// non-UUID id cannot name a network.
func networkIDParam(r *http.Request) (string, bool) {
	id, err := uuid.Parse(mux.Vars(r)["id"])
	if err != nil {
		return "", false
	}
	return id.String(), true
}

const sqlInsertNetwork = `
	INSERT INTO networks (id, name, bridge, cidr, gateway, vlan_id, mtu, organization_id, shared, created_by, created_at, updated_at)
	VALUES ($1, $2, $3, $4::cidr, NULLIF($5, '')::inet, $6, $7, $8::uuid, $9,
		(SELECT u.id FROM users u WHERE u.id = NULLIF($10, '')::uuid), NOW(), NOW())
	RETURNING created_by, created_at, updated_at`

// networkOwnerOrg is the organization a new network belongs to: the body's
// organization_id when given (it must be a uuid), else the creating admin's
// own organization claim, else the default organization.
func networkOwnerOrg(ctx context.Context, bodyOrg string) (string, error) {
	if bodyOrg = strings.TrimSpace(bodyOrg); bodyOrg != "" {
		u, err := uuid.Parse(bodyOrg)
		if err != nil {
			return "", fmt.Errorf("organization_id must be an organization id")
		}
		return u.String(), nil
	}
	claim, _ := ctx.Value("organization_id").(string)
	if org := orgLabelForVM(claim); org != "" {
		return org, nil
	}
	return defaultOrganizationID, nil
}

// createNetworkHandler validates the request, inserts the row and provisions
// the bridge inside one transaction: the row commits only after the host
// side is in place, and a failed provision or commit removes whatever part of
// the bridge was created.
func createNetworkHandler(db *sql.DB, prov provision.Provisioner) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		var req struct {
			Name           string `json:"name"`
			CIDR           string `json:"cidr"`
			Gateway        string `json:"gateway"`
			VLANID         *int   `json:"vlan_id"`
			MTU            *int   `json:"mtu"`
			OrganizationID string `json:"organization_id"`
			Shared         bool   `json:"shared"`
		}
		dec := json.NewDecoder(r.Body)
		dec.DisallowUnknownFields()
		if err := dec.Decode(&req); err != nil {
			writeJSONError(w, http.StatusBadRequest, fmt.Sprintf("invalid request body: %v", err))
			return
		}
		name := strings.TrimSpace(req.Name)
		if !networkNameRE.MatchString(name) {
			writeJSONError(w, http.StatusBadRequest, "name must be 1-63 characters of letters, digits, '.', '_' or '-', starting with a letter or digit")
			return
		}
		vlan := 0
		if req.VLANID != nil {
			if *req.VLANID < 1 || *req.VLANID > 4094 {
				writeJSONError(w, http.StatusBadRequest, "vlan_id must be between 1 and 4094 (omit it for an untagged network)")
				return
			}
			vlan = *req.VLANID
		}
		mtu := provision.DefaultMTU
		if req.MTU != nil {
			mtu = *req.MTU
		}
		orgID, err := networkOwnerOrg(r.Context(), req.OrganizationID)
		if err != nil {
			writeJSONError(w, http.StatusBadRequest, err.Error())
			return
		}
		id := uuid.NewString()
		spec, err := provision.NewSpec(id, req.CIDR, req.Gateway, vlan, mtu)
		if err != nil {
			writeJSONError(w, http.StatusBadRequest, err.Error())
			return
		}
		gateway := ""
		if spec.Gateway.IsValid() {
			gateway = spec.Gateway.String()
		}
		var vlanArg interface{}
		if vlan != 0 {
			vlanArg = vlan
		}
		userID, _ := r.Context().Value("user_id").(string)
		if _, err := uuid.Parse(userID); err != nil {
			userID = ""
		}

		ctx := r.Context()
		tx, err := db.BeginTx(ctx, nil)
		if err != nil {
			writeJSONError(w, http.StatusInternalServerError, "failed to create network")
			return
		}
		defer tx.Rollback() // no-op after Commit

		n := networkRecord{ID: id, Name: name, Bridge: spec.Bridge, CIDR: spec.CIDR.String(), MTU: mtu,
			Gateway: sql.NullString{String: gateway, Valid: gateway != ""}, VLANID: sql.NullInt64{Int64: int64(vlan), Valid: vlan != 0},
			OrganizationID: orgID, Shared: req.Shared}
		err = tx.QueryRowContext(ctx, sqlInsertNetwork, id, name, spec.Bridge, n.CIDR, gateway, vlanArg, mtu, orgID, req.Shared, userID).
			Scan(&n.CreatedBy, &n.CreatedAt, &n.UpdatedAt)
		if err != nil {
			switch pgErrorCode(err) {
			case "23505": // unique_violation (networks_name_lower_key)
				writeJSONError(w, http.StatusConflict, fmt.Sprintf("a network named %q already exists", name))
			case "23P01": // exclusion_violation (networks_cidr_no_overlap)
				writeJSONError(w, http.StatusConflict, fmt.Sprintf("cidr %s overlaps an existing network", n.CIDR))
			case "23503": // foreign_key_violation: organization_id (created_by is resolved in the INSERT)
				writeJSONError(w, http.StatusBadRequest, fmt.Sprintf("organization_id %s does not name an organization", orgID))
			default:
				writeJSONError(w, http.StatusInternalServerError, "failed to create network")
			}
			return
		}

		if err := prov.Ensure(ctx, spec); err != nil {
			_ = tx.Rollback()
			undoHostNetwork(prov.Remove, spec, "create rollback")
			writeProvisionError(w, err)
			return
		}
		if err := tx.Commit(); err != nil {
			undoHostNetwork(prov.Remove, spec, "create rollback")
			writeJSONError(w, http.StatusInternalServerError, "failed to create network")
			return
		}
		writeJSON(w, http.StatusCreated, n.JSON())
	}
}

// updateNetworkSharingHandler serves PATCH /networks/{id} {"shared": bool}.
// Making a network private is refused (409 with their ids) while VMs of
// other organizations are attached: they would stay on a segment their
// organization may no longer use. The row lock conflicts with the FK lock a
// concurrent VM insert takes on the network row.
func updateNetworkSharingHandler(db *sql.DB) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		id, ok := networkIDParam(r)
		if !ok {
			writeJSONError(w, http.StatusNotFound, "network not found")
			return
		}
		var req struct {
			Shared *bool `json:"shared"`
		}
		dec := json.NewDecoder(r.Body)
		dec.DisallowUnknownFields()
		if err := dec.Decode(&req); err != nil {
			writeJSONError(w, http.StatusBadRequest, fmt.Sprintf("invalid request body: %v", err))
			return
		}
		if req.Shared == nil {
			writeJSONError(w, http.StatusBadRequest, "shared (true or false) is required")
			return
		}
		ctx := r.Context()
		tx, err := db.BeginTx(ctx, nil)
		if err != nil {
			writeJSONError(w, http.StatusInternalServerError, "failed to update network")
			return
		}
		defer tx.Rollback() // no-op after Commit

		n, err := scanNetwork(tx.QueryRowContext(ctx, sqlLockNetworkCounted, id))
		if errors.Is(err, sql.ErrNoRows) {
			writeJSONError(w, http.StatusNotFound, "network not found")
			return
		}
		if err != nil {
			writeJSONError(w, http.StatusInternalServerError, "failed to update network")
			return
		}
		if !*req.Shared && n.Shared {
			foreign, err := foreignVMIDs(ctx, tx, id, n.OrganizationID)
			if err != nil {
				writeJSONError(w, http.StatusInternalServerError, "failed to update network")
				return
			}
			if len(foreign) > 0 {
				writeJSON(w, http.StatusConflict, map[string]interface{}{
					"error":  fmt.Sprintf("network %q has %d VM(s) of other organizations attached; delete them before making it private", n.Name, len(foreign)),
					"vm_ids": foreign,
				})
				return
			}
		}
		if err := tx.QueryRowContext(ctx, `UPDATE networks SET shared = $2 WHERE id = $1 RETURNING updated_at`, id, *req.Shared).Scan(&n.UpdatedAt); err != nil {
			writeJSONError(w, http.StatusInternalServerError, "failed to update network")
			return
		}
		if err := tx.Commit(); err != nil {
			writeJSONError(w, http.StatusInternalServerError, "failed to update network")
			return
		}
		n.Shared = *req.Shared
		writeJSON(w, http.StatusOK, n.JSON())
	}
}

// foreignVMIDs lists the VMs on a network whose organization is not the
// network's own (VMs without an organization count as foreign).
func foreignVMIDs(ctx context.Context, tx *sql.Tx, networkID, orgID string) ([]string, error) {
	return queryVMIDs(ctx, tx, `SELECT id::text FROM vms WHERE network_id = $1 AND organization_id IS DISTINCT FROM $2::uuid ORDER BY created_at, id`, networkID, orgID)
}

// deleteNetworkHandler refuses while any VM is attached (409 with their ids),
// then deletes the row and removes the bridge in one transaction: the row is
// only gone once the host side is, and a failed commit re-provisions it.
func deleteNetworkHandler(db *sql.DB, prov provision.Provisioner) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		id, ok := networkIDParam(r)
		if !ok {
			writeJSONError(w, http.StatusNotFound, "network not found")
			return
		}
		ctx := r.Context()
		tx, err := db.BeginTx(ctx, nil)
		if err != nil {
			writeJSONError(w, http.StatusInternalServerError, "failed to delete network")
			return
		}
		defer tx.Rollback() // no-op after Commit

		// FOR UPDATE conflicts with the FK KEY SHARE lock a concurrent VM
		// create takes on this row, so no VM can attach between the check
		// below and the DELETE.
		n, err := scanNetwork(tx.QueryRowContext(ctx, sqlLockNetwork, id))
		if errors.Is(err, sql.ErrNoRows) {
			writeJSONError(w, http.StatusNotFound, "network not found")
			return
		}
		if err != nil {
			writeJSONError(w, http.StatusInternalServerError, "failed to delete network")
			return
		}
		vmIDs, err := attachedVMIDs(ctx, tx, id)
		if err != nil {
			writeJSONError(w, http.StatusInternalServerError, "failed to delete network")
			return
		}
		if len(vmIDs) > 0 {
			writeNetworkInUse(w, n.Name, vmIDs)
			return
		}
		if _, err := tx.ExecContext(ctx, `DELETE FROM networks WHERE id = $1`, id); err != nil {
			if pgErrorCode(err) == "23503" { // foreign_key_violation: vms.network_id
				writeJSONError(w, http.StatusConflict, fmt.Sprintf("network %q is in use by a VM", n.Name))
				return
			}
			writeJSONError(w, http.StatusInternalServerError, "failed to delete network")
			return
		}

		spec, specErr := n.spec()
		if specErr != nil { // unreachable for rows the CHECKs admitted; Remove needs only the id
			spec = provision.Spec{NetworkID: n.ID, Bridge: n.Bridge}
		}
		if err := prov.Remove(ctx, spec); err != nil {
			writeProvisionError(w, err)
			return
		}
		if err := tx.Commit(); err != nil {
			if specErr == nil {
				undoHostNetwork(prov.Ensure, spec, "delete rollback")
			}
			writeJSONError(w, http.StatusInternalServerError, "failed to delete network")
			return
		}
		writeJSON(w, http.StatusOK, map[string]interface{}{"id": id, "name": n.Name, "status": "deleted"})
	}
}

func attachedVMIDs(ctx context.Context, tx *sql.Tx, networkID string) ([]string, error) {
	return queryVMIDs(ctx, tx, `SELECT id::text FROM vms WHERE network_id = $1 ORDER BY created_at, id`, networkID)
}

func queryVMIDs(ctx context.Context, tx *sql.Tx, query string, args ...interface{}) ([]string, error) {
	rows, err := tx.QueryContext(ctx, query, args...)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	var ids []string
	for rows.Next() {
		var vmID string
		if err := rows.Scan(&vmID); err != nil {
			return nil, err
		}
		ids = append(ids, vmID)
	}
	return ids, rows.Err()
}

func writeNetworkInUse(w http.ResponseWriter, name string, vmIDs []string) {
	writeJSON(w, http.StatusConflict, map[string]interface{}{
		"error":  fmt.Sprintf("network %q is in use by %d VM(s); delete them first", name, len(vmIDs)),
		"vm_ids": vmIDs,
	})
}

// writeProvisionError maps host provisioning failures: conditions the caller
// can act on are 4xx; anything else (permissions, kernel errors) is a 500 with
// a fixed sentence, and the host-side cause goes to the log with the request id.
func writeProvisionError(w http.ResponseWriter, err error) {
	switch {
	case errors.Is(err, provision.ErrNoUplink):
		writeJSONError(w, http.StatusBadRequest, err.Error())
	case errors.Is(err, provision.ErrAddressConflict), errors.Is(err, provision.ErrForeignLink), errors.Is(err, provision.ErrBridgeInUse):
		writeJSONError(w, http.StatusConflict, err.Error())
	default:
		writeInternalError(w, "network provisioning failed on this host", err)
	}
}

// undoHostNetwork runs a compensating provisioner call on its own deadline
// (the request may already be cancelled); a failure is logged because the
// response already reports the original error.
func undoHostNetwork(op func(context.Context, provision.Spec) error, spec provision.Spec, what string) {
	ctx, cancel := context.WithTimeout(context.Background(), hostNetworkTimeout)
	defer cancel()
	if err := op(ctx, spec); err != nil {
		log.Printf("networks: %s of %s failed: %v", what, spec.Bridge, err)
	}
}

// reconcileNetworks re-provisions every catalog network at boot: bridges do
// not survive a host reboot, and guests on them cannot start until they are
// back. Failures are logged per network and do not stop the server.
func reconcileNetworks(db *sql.DB, prov provision.Provisioner) {
	ctx, cancel := context.WithTimeout(context.Background(), hostNetworkTimeout)
	defer cancel()
	rows, err := db.QueryContext(ctx, sqlAllNetworksForReconcile)
	if err != nil {
		log.Printf("networks: boot reconcile skipped: %v", err)
		return
	}
	var records []networkRecord
	for rows.Next() {
		n, err := scanNetwork(rows)
		if err != nil {
			log.Printf("networks: boot reconcile: %v", err)
			continue
		}
		records = append(records, n)
	}
	rows.Close()
	for _, n := range records {
		spec, err := n.spec()
		if err == nil {
			err = prov.Ensure(ctx, spec)
		}
		if err != nil {
			log.Printf("networks: boot reconcile of %s (%s) failed: %v", n.Name, n.Bridge, err)
		}
	}
}

// errUnknownNetwork: a VM create named a network_id that is not in this
// node's catalog (a client error, unlike a failed lookup).
var errUnknownNetwork = errors.New("unknown network_id")

// resolveCatalogNetworkForOrg validates a VM create's network_id for a VM of
// organization orgID ("" = a VM without an organization): it must name a
// catalog network on this node that belongs to orgID or is shared. A network
// outside that scope is reported exactly like a missing one, so a create
// cannot probe other organizations' networks. Returns the canonical id.
func resolveCatalogNetworkForOrg(ctx context.Context, db *sql.DB, networkID, orgID string) (string, error) {
	id, err := uuid.Parse(strings.TrimSpace(networkID))
	if err != nil {
		return "", fmt.Errorf("%w: %q is not a network id", errUnknownNetwork, networkID)
	}
	var usable bool
	if err := db.QueryRowContext(ctx,
		`SELECT EXISTS (SELECT 1 FROM networks WHERE id = $1 AND (shared OR organization_id = NULLIF($2, '')::uuid))`,
		id.String(), orgLabelForVM(orgID)).Scan(&usable); err != nil {
		return "", fmt.Errorf("failed to look up network_id: %w", err)
	}
	if !usable {
		return "", fmt.Errorf("%w: no network %s on this node", errUnknownNetwork, id)
	}
	return id.String(), nil
}

// VM interface records (network_interfaces; routes in registerSecureAPIRoutes)
// are bookkeeping: writing one changes nothing on the host or in the guest,
// whose NIC is chosen when the VM is created (vms.network_id). A record names a
// catalog network by storing its bridge name.

// sqlVMInterfaces selects the records of VM $1 in the column order
// scanVMInterface reads. The network is matched on the stored bridge name;
// records written before that stored the network id instead.
const sqlVMInterfaces = `
	SELECT ni.id, ni.vm_id, ni.name, ni.mac_address, ni.ip_address, n.id::text, COALESCE(n.bridge, ni.bridge_name), ni.created_at
	FROM network_interfaces ni
	LEFT JOIN networks n ON ni.bridge_name IN (n.bridge, n.id::text)
	WHERE ni.vm_id::text = $1`

// sqlInterfaceNetworkBridge resolves network $2 for a record of VM $1 under
// the VM-create rule: the network is the VM organization's own or a shared
// one. No row: no such VM. A NULL bridge: no usable network.
const sqlInterfaceNetworkBridge = `
	SELECT n.bridge FROM vms v
	LEFT JOIN networks n ON n.id = $2 AND (n.shared OR n.organization_id = v.organization_id)
	WHERE v.id::text = $1`

type vmInterface struct {
	ID, Name                         string
	VMID, MAC, IP, NetworkID, Bridge sql.NullString
	CreatedAt                        time.Time
}

func scanVMInterface(row rowScanner) (vmInterface, error) {
	var i vmInterface
	err := row.Scan(&i.ID, &i.VMID, &i.Name, &i.MAC, &i.IP, &i.NetworkID, &i.Bridge, &i.CreatedAt)
	return i, err
}

func (i vmInterface) JSON() map[string]interface{} {
	created := i.CreatedAt.Format(time.RFC3339)
	return map[string]interface{}{
		"id":          i.ID,
		"vm_id":       nullableString(i.VMID),
		"name":        i.Name,
		"mac_address": nullableString(i.MAC),
		"ip_address":  nullableString(i.IP),
		"network_id":  nullableString(i.NetworkID),
		"bridge_name": nullableString(i.Bridge),
		"status":      "recorded",
		"created_at":  created,
		"updated_at":  created,
	}
}

// resolveInterfaceNetwork returns the catalog network id and bridge a record
// write of vmID names; both are invalid when networkID is empty. It fails with
// errUnknownNetwork, sql.ErrNoRows (no such VM) or a lookup error.
func resolveInterfaceNetwork(ctx context.Context, db *sql.DB, vmID, networkID string) (id, bridge sql.NullString, err error) {
	if networkID = strings.TrimSpace(networkID); networkID == "" {
		return id, bridge, nil
	}
	parsed, err := uuid.Parse(networkID)
	if err != nil {
		return id, bridge, fmt.Errorf("%w: %q is not a network id", errUnknownNetwork, networkID)
	}
	id = sql.NullString{String: parsed.String(), Valid: true}
	if err := db.QueryRowContext(ctx, sqlInterfaceNetworkBridge, vmID, id.String).Scan(&bridge); err != nil {
		return id, bridge, err
	}
	if !bridge.Valid {
		return id, bridge, fmt.Errorf("%w: no network %s on this node", errUnknownNetwork, id.String)
	}
	return id, bridge, nil
}

// writeInterfaceNetworkError answers a resolveInterfaceNetwork failure.
func writeInterfaceNetworkError(w http.ResponseWriter, err error) {
	switch {
	case errors.Is(err, errUnknownNetwork):
		writeJSONError(w, http.StatusBadRequest, err.Error())
	case errors.Is(err, sql.ErrNoRows):
		writeJSONError(w, http.StatusNotFound, "vm not found")
	default:
		writeInternalError(w, "failed to look up network_id", err)
	}
}

func pgErrorCode(err error) string {
	var pqErr *pq.Error
	if errors.As(err, &pqErr) {
		return string(pqErr.Code)
	}
	return ""
}
