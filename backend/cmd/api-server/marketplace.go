package main

// Capacity marketplace (plan Phase 4). One node's database holds the catalog:
// operators (organizations) are assigned fabric nodes by an admin, list offers
// on them at their own prices, and buyers order KVM guests on those nodes
// (marketplace_orders.go). The guest is metered on the node that runs it,
// collected by billing_collect.go, invoiced at the order's snapshot prices by
// billing_invoices.go and paid out to the operator less the platform take rate
// (marketplace_payouts.go). Every route lives under /api/marketplace; rows of
// another organization answer 404.

import (
	"context"
	"database/sql"
	"encoding/json"
	"errors"
	"math"
	"net/http"
	"os"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"time"
	"unicode/utf8"

	"github.com/google/uuid"
	"github.com/gorilla/mux"
	core_vm "github.com/khryptorgraphics/novacron/backend/core/vm"
	"github.com/lib/pq"
)

// defaultMarketplaceTakeRate is the platform fee on marketplace revenue.
const defaultMarketplaceTakeRate = 0.12

// marketplaceTakeRate reads NOVACRON_MARKETPLACE_TAKE_RATE. An unset,
// unparsable or out-of-range ([0, 0.5]) value gives the default: a typo must
// never hand the platform the whole order or nothing at all.
func marketplaceTakeRate() float64 {
	v, err := strconv.ParseFloat(strings.TrimSpace(os.Getenv("NOVACRON_MARKETPLACE_TAKE_RATE")), 64)
	if err != nil || math.IsNaN(v) || v < 0 || v > 0.5 {
		return defaultMarketplaceTakeRate
	}
	return v
}

// marketplaceNodeProfiles is the live node inventory (capacity plus measured
// links). wait=true (an order's capacity check) waits for a peer not observed
// yet; browse views pass false and see it unreachable meanwhile. A package
// variable so handler tests can supply a fixed fabric.
var marketplaceNodeProfiles = func(db *sql.DB, vmManager *core_vm.VMManager, storagePath string, wait bool) []nodeProfile {
	if wait {
		return nodeProfiles(vmManager, storagePath, db)
	}
	return inventoryNodeProfiles(vmManager, storagePath, db)
}

// marketplace carries the dependencies every marketplace handler shares.
type marketplace struct {
	db          *sql.DB
	vmManager   *core_vm.VMManager
	storagePath string
}

// registerMarketplaceRoutes mounts the marketplace API under /marketplace on
// the authenticated API router.
func registerMarketplaceRoutes(apiRouter *mux.Router, db *sql.DB, vmManager *core_vm.VMManager, storagePath string) {
	if db == nil {
		return
	}
	m := &marketplace{db: db, vmManager: vmManager, storagePath: storagePath}
	r := apiRouter.PathPrefix("/marketplace").Subrouter()

	r.HandleFunc("/operators", m.listOperators).Methods(http.MethodGet)
	r.HandleFunc("/operators", m.registerOperator).Methods(http.MethodPost)
	r.HandleFunc("/operators/me", m.getMyOperator).Methods(http.MethodGet)
	r.HandleFunc("/operators/me", m.updateMyOperator).Methods(http.MethodPut)
	r.HandleFunc("/operators/{org_id}/status", m.setOperatorStatus).Methods(http.MethodPut)

	r.HandleFunc("/nodes", m.listNodes).Methods(http.MethodGet)
	r.HandleFunc("/nodes/{node_id}", m.assignNode).Methods(http.MethodPut)

	r.HandleFunc("/offers", m.listOffers).Methods(http.MethodGet)
	r.HandleFunc("/offers", m.createOffer).Methods(http.MethodPost)
	r.HandleFunc("/offers/{id}", m.getOffer).Methods(http.MethodGet)
	r.HandleFunc("/offers/{id}", m.updateOffer).Methods(http.MethodPut)
	r.HandleFunc("/offers/{id}/status", m.setOfferStatus).Methods(http.MethodPost)

	m.registerOrderRoutes(r)
	m.registerPayoutRoutes(r)
}

// ---------------------------------------------------------------- helpers

func mpIsAdmin(ctx context.Context) bool { return hasAnyRole(ctx, "admin", "super-admin") }

func mpIsOperator(ctx context.Context) bool {
	return hasAnyRole(ctx, "operator", "admin", "super-admin")
}

// caller resolves the caller's organization and user id, answering the error
// itself when it cannot.
func (m *marketplace) caller(w http.ResponseWriter, r *http.Request) (orgID, userID string, ok bool) {
	orgID, userID, err := callerOrganization(r.Context(), m.db)
	if err != nil {
		switch {
		case errors.Is(err, sql.ErrNoRows):
			writeJSONError(w, http.StatusForbidden, "caller has no user record")
		default:
			writeJSONError(w, errStatusOf(err), "caller organization could not be resolved")
		}
		return "", "", false
	}
	return orgID, userID, true
}

// decodeBody reads a JSON request body of at most 1 MiB.
func decodeBody(w http.ResponseWriter, r *http.Request, v interface{}) bool {
	if err := json.NewDecoder(http.MaxBytesReader(w, r.Body, 1<<20)).Decode(v); err != nil {
		writeJSONError(w, http.StatusBadRequest, "invalid JSON body")
		return false
	}
	return true
}

func isUUID(s string) bool {
	_, err := uuid.Parse(s)
	return err == nil
}

func runeLenBetween(s string, lo, hi int) bool {
	n := utf8.RuneCountInString(s)
	return n >= lo && n <= hi
}

// ---------------------------------------------------------------- operators

type marketplaceOperator struct {
	OrganizationID  string    `json:"organization_id"`
	DisplayName     string    `json:"display_name"`
	Description     string    `json:"description"`
	ContactEmail    string    `json:"contact_email"`
	StripeAccountID string    `json:"stripe_account_id"`
	Status          string    `json:"status"`
	CreatedAt       time.Time `json:"created_at"`
	UpdatedAt       time.Time `json:"updated_at"`
}

// marketplace_operators statements. Each SELECT/RETURNING list is the column
// order scanOperator reads.
const (
	sqlOperatorByOrg = `SELECT organization_id::text, display_name, description, contact_email, stripe_account_id, status, created_at, updated_at
		FROM marketplace_operators WHERE organization_id = $1`
	sqlOperatorsPage = `SELECT organization_id::text, display_name, description, contact_email, stripe_account_id, status, created_at, updated_at
		FROM marketplace_operators ORDER BY created_at DESC, organization_id LIMIT $1 OFFSET $2`
	sqlInsertOperator = `
		INSERT INTO marketplace_operators (organization_id, display_name, description, contact_email, stripe_account_id)
		VALUES ($1, $2, $3, $4, $5)
		ON CONFLICT (organization_id) DO NOTHING
		RETURNING organization_id::text, display_name, description, contact_email, stripe_account_id, status, created_at, updated_at`
	sqlUpdateOperator = `
		UPDATE marketplace_operators
		SET display_name = $2, description = $3, contact_email = $4, stripe_account_id = $5, updated_at = NOW()
		WHERE organization_id = $1
		RETURNING organization_id::text, display_name, description, contact_email, stripe_account_id, status, created_at, updated_at`
	sqlSetOperatorStatus = `
		UPDATE marketplace_operators SET status = $2, updated_at = NOW()
		WHERE organization_id = $1
		RETURNING organization_id::text, display_name, description, contact_email, stripe_account_id, status, created_at, updated_at`
)

func scanOperator(s rowScanner) (marketplaceOperator, error) {
	var op marketplaceOperator
	err := s.Scan(&op.OrganizationID, &op.DisplayName, &op.Description, &op.ContactEmail,
		&op.StripeAccountID, &op.Status, &op.CreatedAt, &op.UpdatedAt)
	return op, err
}

type operatorInput struct {
	DisplayName     string `json:"display_name"`
	Description     string `json:"description"`
	ContactEmail    string `json:"contact_email"`
	StripeAccountID string `json:"stripe_account_id"`
}

func (in *operatorInput) normalize() {
	in.DisplayName = strings.TrimSpace(in.DisplayName)
	in.Description = strings.TrimSpace(in.Description)
	in.ContactEmail = strings.TrimSpace(in.ContactEmail)
	in.StripeAccountID = strings.TrimSpace(in.StripeAccountID)
}

func validateOperatorInput(in operatorInput) error {
	switch {
	case !runeLenBetween(in.DisplayName, 3, 80):
		return errors.New("display_name must be 3 to 80 characters")
	case utf8.RuneCountInString(in.Description) > 2000:
		return errors.New("description must be at most 2000 characters")
	case len(in.ContactEmail) > 254 || (in.ContactEmail != "" && !strings.Contains(in.ContactEmail, "@")):
		return errors.New("contact_email is not an email address")
	case in.StripeAccountID != "" && (!strings.HasPrefix(in.StripeAccountID, "acct_") || len(in.StripeAccountID) > 255):
		return errors.New("stripe_account_id must be a Stripe account id (acct_...)")
	}
	return nil
}

// loadOperator reads one operator; ok=false when the organization has none.
func (m *marketplace) loadOperator(ctx context.Context, orgID string) (marketplaceOperator, bool, error) {
	op, err := scanOperator(m.db.QueryRowContext(ctx, sqlOperatorByOrg, orgID))
	if errors.Is(err, sql.ErrNoRows) {
		return op, false, nil
	}
	return op, err == nil, err
}

// Marketplace list paging: ?limit= (default 50, max 500) and ?offset=.
const (
	marketplaceDefaultLimit = 50
	marketplaceMaxLimit     = 500
)

// marketplacePage reads ?limit= and ?offset= for the marketplace lists; see
// listPage.
func marketplacePage(w http.ResponseWriter, r *http.Request) (limit, offset int, ok bool) {
	return listPage(w, r, marketplaceDefaultLimit, marketplaceMaxLimit)
}

func (m *marketplace) listOperators(w http.ResponseWriter, r *http.Request) {
	if !mpIsAdmin(r.Context()) {
		writeJSONError(w, http.StatusForbidden, "admin role required")
		return
	}
	limit, offset, ok := marketplacePage(w, r)
	if !ok {
		return
	}
	rows, err := m.db.QueryContext(r.Context(), sqlOperatorsPage, limit+1, offset)
	if err != nil {
		writeJSONError(w, http.StatusInternalServerError, "operator query failed")
		return
	}
	defer rows.Close()
	ops := []marketplaceOperator{}
	for rows.Next() {
		op, err := scanOperator(rows)
		if err != nil {
			writeJSONError(w, http.StatusInternalServerError, "operator scan failed")
			return
		}
		ops = append(ops, op)
	}
	hasMore := len(ops) > limit
	if hasMore {
		ops = ops[:limit]
	}
	writeJSON(w, http.StatusOK, pageBody("operators", ops, limit, offset, hasMore))
}

func (m *marketplace) registerOperator(w http.ResponseWriter, r *http.Request) {
	if !mpIsOperator(r.Context()) {
		writeJSONError(w, http.StatusForbidden, "operator role required")
		return
	}
	orgID, _, ok := m.caller(w, r)
	if !ok {
		return
	}
	var in operatorInput
	if !decodeBody(w, r, &in) {
		return
	}
	in.normalize()
	if err := validateOperatorInput(in); err != nil {
		writeJSONError(w, http.StatusBadRequest, err.Error())
		return
	}
	op, err := scanOperator(m.db.QueryRowContext(r.Context(), sqlInsertOperator,
		orgID, in.DisplayName, in.Description, in.ContactEmail, in.StripeAccountID))
	switch {
	case errors.Is(err, sql.ErrNoRows):
		writeJSONError(w, http.StatusConflict, "organization is already a marketplace operator")
	case err != nil:
		writeJSONError(w, http.StatusInternalServerError, "operator registration failed")
	default:
		writeJSON(w, http.StatusCreated, op)
	}
}

func (m *marketplace) getMyOperator(w http.ResponseWriter, r *http.Request) {
	if !mpIsOperator(r.Context()) {
		writeJSONError(w, http.StatusForbidden, "operator role required")
		return
	}
	orgID, _, ok := m.caller(w, r)
	if !ok {
		return
	}
	op, found, err := m.loadOperator(r.Context(), orgID)
	switch {
	case err != nil:
		writeJSONError(w, http.StatusInternalServerError, "operator query failed")
	case !found:
		writeJSONError(w, http.StatusNotFound, "organization is not a marketplace operator")
	default:
		writeJSON(w, http.StatusOK, op)
	}
}

func (m *marketplace) updateMyOperator(w http.ResponseWriter, r *http.Request) {
	if !mpIsOperator(r.Context()) {
		writeJSONError(w, http.StatusForbidden, "operator role required")
		return
	}
	orgID, _, ok := m.caller(w, r)
	if !ok {
		return
	}
	var in operatorInput
	if !decodeBody(w, r, &in) {
		return
	}
	in.normalize()
	if err := validateOperatorInput(in); err != nil {
		writeJSONError(w, http.StatusBadRequest, err.Error())
		return
	}
	op, err := scanOperator(m.db.QueryRowContext(r.Context(), sqlUpdateOperator,
		orgID, in.DisplayName, in.Description, in.ContactEmail, in.StripeAccountID))
	switch {
	case errors.Is(err, sql.ErrNoRows):
		writeJSONError(w, http.StatusNotFound, "organization is not a marketplace operator")
	case err != nil:
		writeJSONError(w, http.StatusInternalServerError, "operator update failed")
	default:
		writeJSON(w, http.StatusOK, op)
	}
}

func (m *marketplace) setOperatorStatus(w http.ResponseWriter, r *http.Request) {
	if !mpIsAdmin(r.Context()) {
		writeJSONError(w, http.StatusForbidden, "admin role required")
		return
	}
	orgID := mux.Vars(r)["org_id"]
	var in struct {
		Status string `json:"status"`
	}
	if !decodeBody(w, r, &in) {
		return
	}
	if in.Status != "active" && in.Status != "suspended" {
		writeJSONError(w, http.StatusBadRequest, `status must be "active" or "suspended"`)
		return
	}
	if !isUUID(orgID) {
		writeJSONError(w, http.StatusNotFound, "operator not found")
		return
	}
	op, err := scanOperator(m.db.QueryRowContext(r.Context(), sqlSetOperatorStatus, orgID, in.Status))
	switch {
	case errors.Is(err, sql.ErrNoRows):
		writeJSONError(w, http.StatusNotFound, "operator not found")
	case err != nil:
		writeJSONError(w, http.StatusInternalServerError, "operator status update failed")
	default:
		writeJSON(w, http.StatusOK, op)
	}
}

// ---------------------------------------------------------------- nodes

type marketplaceNode struct {
	NodeID                 string  `json:"node_id"`
	Arch                   string  `json:"arch"`
	Cores                  int     `json:"cores"`
	MemTotalMB             int64   `json:"mem_total_mb"`
	MemAvailableMB         int64   `json:"mem_available_mb"`
	StorageFreeGB          int64   `json:"storage_free_gb"`
	Reachable              bool    `json:"reachable"`
	OperatorOrganizationID *string `json:"operator_organization_id"`
	OperatorName           *string `json:"operator_name"`
}

type nodeAssignment struct{ OperatorOrg, OperatorName string }

// nodeAssignments reads node -> operator assignments, optionally for one
// operator organization ("" = all).
func (m *marketplace) nodeAssignments(ctx context.Context, operatorOrg string) (map[string]nodeAssignment, error) {
	query := `SELECT n.node_id, n.operator_organization_id::text, op.display_name
		FROM marketplace_nodes n
		JOIN marketplace_operators op ON op.organization_id = n.operator_organization_id`
	args := []interface{}{}
	if operatorOrg != "" {
		query += ` WHERE n.operator_organization_id = $1`
		args = append(args, operatorOrg)
	}
	rows, err := m.db.QueryContext(ctx, query, args...)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	out := map[string]nodeAssignment{}
	for rows.Next() {
		var id string
		var a nodeAssignment
		if err := rows.Scan(&id, &a.OperatorOrg, &a.OperatorName); err != nil {
			return nil, err
		}
		out[id] = a
	}
	return out, rows.Err()
}

func nodeViewFor(nodeID string, p *nodeProfile, a *nodeAssignment) marketplaceNode {
	v := marketplaceNode{NodeID: nodeID}
	if p != nil {
		v.Arch, v.Cores, v.MemTotalMB = p.Arch, p.Cores, p.MemTotalMB
		v.MemAvailableMB, v.StorageFreeGB, v.Reachable = p.memAvailMB(), p.StorageFreeGB, p.Reachable
	}
	if a != nil {
		org, name := a.OperatorOrg, a.OperatorName
		v.OperatorOrganizationID, v.OperatorName = &org, &name
	}
	return v
}

// buildNodeViews merges live capacities with assignments. all=true lists every
// node the fabric reports plus assigned nodes it no longer reports (so an
// admin can still unassign them); all=false lists only the assigned nodes.
func buildNodeViews(profiles []nodeProfile, assigned map[string]nodeAssignment, all bool) []marketplaceNode {
	byID := map[string]*nodeProfile{}
	for i := range profiles {
		byID[profiles[i].NodeID] = &profiles[i]
	}
	out := []marketplaceNode{}
	seen := map[string]bool{}
	if all {
		for i := range profiles {
			id := profiles[i].NodeID
			var a *nodeAssignment
			if as, ok := assigned[id]; ok {
				a = &as
			}
			out = append(out, nodeViewFor(id, &profiles[i], a))
			seen[id] = true
		}
	}
	ids := make([]string, 0, len(assigned))
	for id := range assigned {
		if !seen[id] {
			ids = append(ids, id)
		}
	}
	sort.Strings(ids)
	for _, id := range ids {
		a := assigned[id]
		out = append(out, nodeViewFor(id, byID[id], &a))
	}
	return out
}

func (m *marketplace) listNodes(w http.ResponseWriter, r *http.Request) {
	admin := mpIsAdmin(r.Context())
	scope := ""
	if !admin {
		orgID, _, ok := m.caller(w, r)
		if !ok {
			return
		}
		scope = orgID
	}
	assigned, err := m.nodeAssignments(r.Context(), scope)
	if err != nil {
		writeJSONError(w, http.StatusInternalServerError, "node query failed")
		return
	}
	profiles := marketplaceNodeProfiles(m.db, m.vmManager, m.storagePath, false)
	writeJSON(w, http.StatusOK, map[string]interface{}{"nodes": buildNodeViews(profiles, assigned, admin)})
}

func (m *marketplace) assignNode(w http.ResponseWriter, r *http.Request) {
	if !mpIsAdmin(r.Context()) {
		writeJSONError(w, http.StatusForbidden, "admin role required")
		return
	}
	nodeID := strings.TrimSpace(mux.Vars(r)["node_id"])
	var in struct {
		OperatorOrganizationID string `json:"operator_organization_id"`
	}
	if !decodeBody(w, r, &in) {
		return
	}
	target := strings.TrimSpace(in.OperatorOrganizationID)
	ctx := r.Context()

	// The node may not change hands (or be released) while an offer of its
	// current operator still lists it.
	var current string
	err := m.db.QueryRowContext(ctx,
		`SELECT operator_organization_id::text FROM marketplace_nodes WHERE node_id = $1`, nodeID).Scan(&current)
	if err != nil && !errors.Is(err, sql.ErrNoRows) {
		writeJSONError(w, http.StatusInternalServerError, "node query failed")
		return
	}
	if current != "" && current != target {
		var live int
		if err := m.db.QueryRowContext(ctx,
			`SELECT COUNT(*) FROM marketplace_offers WHERE node_id = $1 AND status <> 'retired'`, nodeID).Scan(&live); err != nil {
			writeJSONError(w, http.StatusInternalServerError, "offer query failed")
			return
		}
		if live > 0 {
			writeJSONError(w, http.StatusConflict, "node is used by offers that are not retired")
			return
		}
	}

	if target == "" {
		if current != "" {
			if _, err := m.db.ExecContext(ctx, `DELETE FROM marketplace_nodes WHERE node_id = $1`, nodeID); err != nil {
				var pqErr *pq.Error
				if errors.As(err, &pqErr) && pqErr.Code == "23503" {
					writeJSONError(w, http.StatusConflict, "node has offers with order history")
					return
				}
				writeJSONError(w, http.StatusInternalServerError, "node release failed")
				return
			}
		}
		writeJSON(w, http.StatusOK, marketplaceNode{NodeID: nodeID})
		return
	}

	if !isUUID(target) {
		writeJSONError(w, http.StatusBadRequest, "operator_organization_id is not a registered operator")
		return
	}
	op, found, err := m.loadOperator(ctx, target)
	if err != nil {
		writeJSONError(w, http.StatusInternalServerError, "operator query failed")
		return
	}
	if !found {
		writeJSONError(w, http.StatusBadRequest, "operator_organization_id is not a registered operator")
		return
	}
	if _, err := m.db.ExecContext(ctx, `
		INSERT INTO marketplace_nodes (node_id, operator_organization_id) VALUES ($1, $2)
		ON CONFLICT (node_id) DO UPDATE SET operator_organization_id = EXCLUDED.operator_organization_id, assigned_at = NOW()`,
		nodeID, target); err != nil {
		writeJSONError(w, http.StatusInternalServerError, "node assignment failed")
		return
	}
	var p *nodeProfile
	for _, prof := range marketplaceNodeProfiles(m.db, m.vmManager, m.storagePath, false) {
		if prof.NodeID == nodeID {
			pp := prof
			p = &pp
			break
		}
	}
	writeJSON(w, http.StatusOK, nodeViewFor(nodeID, p, &nodeAssignment{OperatorOrg: op.OrganizationID, OperatorName: op.DisplayName}))
}

// ---------------------------------------------------------------- offers

type offerInput struct {
	NodeID          string   `json:"node_id"`
	Title           string   `json:"title"`
	Description     string   `json:"description"`
	Tags            []string `json:"tags"`
	USDPerVCPUHour  float64  `json:"usd_per_vcpu_hour"`
	USDPerGBEgress  float64  `json:"usd_per_gb_egress"`
	USDPerMigration float64  `json:"usd_per_migration"`
	MaxVCPUs        int      `json:"max_vcpus"`
	MaxMemoryMB     int      `json:"max_memory_mb"`
	MaxDiskGB       int      `json:"max_disk_gb"`
}

var offerTagPattern = regexp.MustCompile(`^[a-z0-9-]{1,24}$`)

// validateOfferInput checks the fields an operator controls: title 3..120
// characters, finite non-negative prices, positive maxima, at most 8 tags of
// 1..24 characters from [a-z0-9-].
func validateOfferInput(in offerInput) error {
	title := strings.TrimSpace(in.Title)
	if !runeLenBetween(title, 3, 120) {
		return errors.New("title must be 3 to 120 characters")
	}
	if utf8.RuneCountInString(in.Description) > 5000 {
		return errors.New("description must be at most 5000 characters")
	}
	for name, p := range map[string]float64{
		"usd_per_vcpu_hour": in.USDPerVCPUHour, "usd_per_gb_egress": in.USDPerGBEgress, "usd_per_migration": in.USDPerMigration,
	} {
		if math.IsNaN(p) || math.IsInf(p, 0) || p < 0 {
			return errors.New(name + " must be a finite number >= 0")
		}
	}
	if in.MaxVCPUs <= 0 || in.MaxMemoryMB <= 0 || in.MaxDiskGB <= 0 {
		return errors.New("max_vcpus, max_memory_mb and max_disk_gb must be > 0")
	}
	if len(in.Tags) > 8 {
		return errors.New("at most 8 tags")
	}
	for _, t := range in.Tags {
		if !offerTagPattern.MatchString(t) {
			return errors.New("tags must be 1 to 24 characters of a-z, 0-9 and -")
		}
	}
	return nil
}

type offerNode struct {
	Arch           string `json:"arch"`
	Cores          int    `json:"cores"`
	MemTotalMB     int64  `json:"mem_total_mb"`
	MemAvailableMB int64  `json:"mem_available_mb"`
	StorageFreeGB  int64  `json:"storage_free_gb"`
	Reachable      bool   `json:"reachable"`
	// DrainState is draining or drained while the node is in maintenance.
	DrainState string `json:"drain_state,omitempty"`
}

// offerLink holds only what was measured: an unmeasured half stays zero and is
// left out of the JSON rather than reported as 0.
type offerLink struct {
	RTTMS         float64 `json:"rtt_ms,omitempty"`
	ThroughputBps float64 `json:"throughput_bps,omitempty"`
}

type offerView struct {
	ID                     string     `json:"id"`
	OperatorOrganizationID string     `json:"operator_organization_id"`
	OperatorName           string     `json:"operator_name"`
	NodeID                 string     `json:"node_id"`
	Title                  string     `json:"title"`
	Description            string     `json:"description"`
	Tags                   []string   `json:"tags"`
	USDPerVCPUHour         float64    `json:"usd_per_vcpu_hour"`
	USDPerGBEgress         float64    `json:"usd_per_gb_egress"`
	USDPerMigration        float64    `json:"usd_per_migration"`
	MaxVCPUs               int        `json:"max_vcpus"`
	MaxMemoryMB            int        `json:"max_memory_mb"`
	MaxDiskGB              int        `json:"max_disk_gb"`
	Status                 string     `json:"status"`
	CreatedAt              time.Time  `json:"created_at"`
	UpdatedAt              time.Time  `json:"updated_at"`
	Node                   *offerNode `json:"node"`
	Link                   *offerLink `json:"link"`
	RatingAvg              float64    `json:"rating_avg"`
	RatingCount            int        `json:"rating_count"`

	operatorStatus string
}

type offerReview struct {
	Rating    int       `json:"rating"`
	Comment   string    `json:"comment"`
	CreatedAt time.Time `json:"created_at"`
}

type offerDetail struct {
	offerView
	Reviews []offerReview `json:"reviews"`
}

// Offer statements. Each SELECT list is the column order scanOffer reads.
const (
	sqlOfferByID = `
	SELECT f.id::text, f.operator_organization_id::text, op.display_name, op.status, f.node_id,
	       f.title, f.description, f.tags,
	       f.usd_per_vcpu_hour, f.usd_per_gb_egress, f.usd_per_migration,
	       f.max_vcpus, f.max_memory_mb, f.max_disk_gb, f.status, f.created_at, f.updated_at,
	       COALESCE(rv.avg_rating, 0), COALESCE(rv.cnt, 0)
	FROM marketplace_offers f
	JOIN marketplace_operators op ON op.organization_id = f.operator_organization_id
	LEFT JOIN (SELECT offer_id, AVG(rating)::float8 AS avg_rating, COUNT(*) AS cnt
	           FROM marketplace_reviews GROUP BY offer_id) rv ON rv.offer_id = f.id
	WHERE f.id = $1`
	// sqlListedOffers: active offers of active operators.
	sqlListedOffers = `
	SELECT f.id::text, f.operator_organization_id::text, op.display_name, op.status, f.node_id,
	       f.title, f.description, f.tags,
	       f.usd_per_vcpu_hour, f.usd_per_gb_egress, f.usd_per_migration,
	       f.max_vcpus, f.max_memory_mb, f.max_disk_gb, f.status, f.created_at, f.updated_at,
	       COALESCE(rv.avg_rating, 0), COALESCE(rv.cnt, 0)
	FROM marketplace_offers f
	JOIN marketplace_operators op ON op.organization_id = f.operator_organization_id
	LEFT JOIN (SELECT offer_id, AVG(rating)::float8 AS avg_rating, COUNT(*) AS cnt
	           FROM marketplace_reviews GROUP BY offer_id) rv ON rv.offer_id = f.id
	WHERE f.status = 'active' AND op.status = 'active'
	ORDER BY f.created_at DESC`
	// sqlOperatorOffers: every offer of one operator ($1), in any status.
	sqlOperatorOffers = `
	SELECT f.id::text, f.operator_organization_id::text, op.display_name, op.status, f.node_id,
	       f.title, f.description, f.tags,
	       f.usd_per_vcpu_hour, f.usd_per_gb_egress, f.usd_per_migration,
	       f.max_vcpus, f.max_memory_mb, f.max_disk_gb, f.status, f.created_at, f.updated_at,
	       COALESCE(rv.avg_rating, 0), COALESCE(rv.cnt, 0)
	FROM marketplace_offers f
	JOIN marketplace_operators op ON op.organization_id = f.operator_organization_id
	LEFT JOIN (SELECT offer_id, AVG(rating)::float8 AS avg_rating, COUNT(*) AS cnt
	           FROM marketplace_reviews GROUP BY offer_id) rv ON rv.offer_id = f.id
	WHERE f.operator_organization_id = $1
	ORDER BY f.created_at DESC`
)

func scanOffer(s rowScanner) (offerView, error) {
	var o offerView
	var tags []string
	err := s.Scan(&o.ID, &o.OperatorOrganizationID, &o.OperatorName, &o.operatorStatus, &o.NodeID,
		&o.Title, &o.Description, pq.Array(&tags),
		&o.USDPerVCPUHour, &o.USDPerGBEgress, &o.USDPerMigration,
		&o.MaxVCPUs, &o.MaxMemoryMB, &o.MaxDiskGB, &o.Status, &o.CreatedAt, &o.UpdatedAt,
		&o.RatingAvg, &o.RatingCount)
	if tags == nil {
		tags = []string{}
	}
	o.Tags = tags
	return o, err
}

// loadOffer reads one offer; ok=false when it does not exist.
func (m *marketplace) loadOffer(ctx context.Context, id string) (offerView, bool, error) {
	if !isUUID(id) {
		return offerView{}, false, nil
	}
	o, err := scanOffer(m.db.QueryRowContext(ctx, sqlOfferByID, id))
	if errors.Is(err, sql.ErrNoRows) {
		return o, false, nil
	}
	return o, err == nil, err
}

// publiclyListed is true for an active offer of an active operator.
func (o offerView) publiclyListed() bool {
	return o.Status == "active" && o.operatorStatus == "active"
}

// attachNodes fills each offer's live node figures and measured link.
func attachNodes(offers []offerView, profiles []nodeProfile) {
	byID := map[string]nodeProfile{}
	for _, p := range profiles {
		byID[p.NodeID] = p
	}
	for i := range offers {
		p, ok := byID[offers[i].NodeID]
		if !ok {
			continue
		}
		offers[i].Node = &offerNode{
			Arch: p.Arch, Cores: p.Cores, MemTotalMB: p.MemTotalMB,
			MemAvailableMB: p.memAvailMB(), StorageFreeGB: p.StorageFreeGB, Reachable: p.Reachable,
			DrainState: p.DrainState,
		}
		offers[i].Link = measuredLink(p)
	}
}

// measuredLink reports a node's link only when something was measured: a
// fresh heartbeat RTT or a fresh outbound throughput probe.
func measuredLink(p nodeProfile) *offerLink {
	if p.Link == nil {
		return nil
	}
	var l offerLink
	measured := false
	if !p.Link.RTTStale && p.Link.RTTMS > 0 {
		l.RTTMS, measured = p.Link.RTTMS, true
	}
	if out := p.Link.Outbound; out != nil && !out.Stale && out.ThroughputBps > 0 {
		l.ThroughputBps, measured = out.ThroughputBps, true
	}
	if !measured {
		return nil
	}
	return &l
}

// offerFilter is the browse query. Zero values mean "no constraint";
// MaxPrice is a pointer because a 0 ceiling is a real filter.
type offerFilter struct {
	Q           string
	Arch        string
	MinVCPUs    int
	MinMemoryMB int
	MaxPrice    *float64
	Tag         string
}

// offerMatches applies the browse filter to one offer: q matches title,
// description and tags case-insensitively; arch must equal the node's; the
// offer must allow at least the minimum vCPUs and memory; its vCPU price must
// not exceed the ceiling; tag must be one of its tags.
func offerMatches(o offerView, f offerFilter) bool {
	if q := strings.ToLower(strings.TrimSpace(f.Q)); q != "" {
		hit := strings.Contains(strings.ToLower(o.Title), q) || strings.Contains(strings.ToLower(o.Description), q)
		for _, t := range o.Tags {
			hit = hit || strings.Contains(strings.ToLower(t), q)
		}
		if !hit {
			return false
		}
	}
	if f.Arch != "" && (o.Node == nil || !strings.EqualFold(o.Node.Arch, f.Arch)) {
		return false
	}
	if o.MaxVCPUs < f.MinVCPUs || o.MaxMemoryMB < f.MinMemoryMB {
		return false
	}
	if f.MaxPrice != nil && o.USDPerVCPUHour > *f.MaxPrice {
		return false
	}
	if f.Tag != "" {
		found := false
		for _, t := range o.Tags {
			if strings.EqualFold(t, f.Tag) {
				found = true
				break
			}
		}
		if !found {
			return false
		}
	}
	return true
}

// sortOffers orders the browse result: "price" (default) ascending vCPU price,
// "rating" descending average then review count, "capacity" descending free
// memory on the offer's node (unknown nodes last). Ties keep a stable order.
func sortOffers(offers []offerView, by string) {
	freeMem := func(o offerView) int64 {
		if o.Node == nil {
			return -1
		}
		return o.Node.MemAvailableMB
	}
	switch by {
	case "rating":
		sort.SliceStable(offers, func(i, j int) bool {
			if offers[i].RatingAvg != offers[j].RatingAvg {
				return offers[i].RatingAvg > offers[j].RatingAvg
			}
			return offers[i].RatingCount > offers[j].RatingCount
		})
	case "capacity":
		sort.SliceStable(offers, func(i, j int) bool { return freeMem(offers[i]) > freeMem(offers[j]) })
	default:
		sort.SliceStable(offers, func(i, j int) bool { return offers[i].USDPerVCPUHour < offers[j].USDPerVCPUHour })
	}
}

func parseOfferFilter(r *http.Request) (offerFilter, error) {
	q := r.URL.Query()
	f := offerFilter{Q: q.Get("q"), Arch: strings.TrimSpace(q.Get("arch")), Tag: strings.TrimSpace(q.Get("tag"))}
	intParam := func(name string, dst *int) error {
		if v := strings.TrimSpace(q.Get(name)); v != "" {
			n, err := strconv.Atoi(v)
			if err != nil || n < 0 {
				return errors.New(name + " must be a non-negative integer")
			}
			*dst = n
		}
		return nil
	}
	if err := intParam("min_vcpus", &f.MinVCPUs); err != nil {
		return f, err
	}
	if err := intParam("min_memory_mb", &f.MinMemoryMB); err != nil {
		return f, err
	}
	if v := strings.TrimSpace(q.Get("max_price")); v != "" {
		p, err := strconv.ParseFloat(v, 64)
		if err != nil || math.IsNaN(p) || p < 0 {
			return f, errors.New("max_price must be a number >= 0")
		}
		f.MaxPrice = &p
	}
	return f, nil
}

func (m *marketplace) listOffers(w http.ResponseWriter, r *http.Request) {
	filter, err := parseOfferFilter(r)
	if err != nil {
		writeJSONError(w, http.StatusBadRequest, err.Error())
		return
	}
	limit, offset, ok := marketplacePage(w, r)
	if !ok {
		return
	}
	query, args := sqlListedOffers, []interface{}{}
	mine := r.URL.Query().Get("mine") == "1"
	if mine {
		orgID, _, ok := m.caller(w, r)
		if !ok {
			return
		}
		query, args = sqlOperatorOffers, []interface{}{orgID}
	}
	rows, err := m.db.QueryContext(r.Context(), query, args...)
	if err != nil {
		writeJSONError(w, http.StatusInternalServerError, "offer query failed")
		return
	}
	offers := []offerView{}
	for rows.Next() {
		o, err := scanOffer(rows)
		if err != nil {
			rows.Close()
			writeJSONError(w, http.StatusInternalServerError, "offer scan failed")
			return
		}
		offers = append(offers, o)
	}
	rows.Close()
	if len(offers) > 0 {
		attachNodes(offers, marketplaceNodeProfiles(m.db, m.vmManager, m.storagePath, false))
	}
	out := offers[:0]
	for _, o := range offers {
		// A node in maintenance takes no orders: browse leaves its offers out,
		// the operator's own list keeps them, marked by node.drain_state.
		if !mine && o.Node != nil && outOfService(o.Node.DrainState) {
			continue
		}
		if offerMatches(o, filter) {
			out = append(out, o)
		}
	}
	sortOffers(out, r.URL.Query().Get("sort"))
	// Filters and sort need the live node data, so the page is cut after them.
	hasMore := offset+limit < len(out)
	if offset >= len(out) {
		out = out[:0]
	} else {
		out = out[offset:]
	}
	if len(out) > limit {
		out = out[:limit]
	}
	writeJSON(w, http.StatusOK, pageBody("offers", out, limit, offset, hasMore))
}

// visibleOffer loads an offer the caller may see: listed offers to anyone,
// unlisted ones only to their operator and admins. ok=false has been answered.
func (m *marketplace) visibleOffer(w http.ResponseWriter, r *http.Request, id string) (offerView, bool) {
	o, found, err := m.loadOffer(r.Context(), id)
	if err != nil {
		writeJSONError(w, http.StatusInternalServerError, "offer query failed")
		return o, false
	}
	if !found {
		writeJSONError(w, http.StatusNotFound, "offer not found")
		return o, false
	}
	if o.publiclyListed() || mpIsAdmin(r.Context()) {
		return o, true
	}
	orgID, _, ok := m.caller(w, r)
	if !ok {
		return o, false
	}
	if orgID != o.OperatorOrganizationID {
		writeJSONError(w, http.StatusNotFound, "offer not found")
		return o, false
	}
	return o, true
}

func (m *marketplace) getOffer(w http.ResponseWriter, r *http.Request) {
	o, ok := m.visibleOffer(w, r, mux.Vars(r)["id"])
	if !ok {
		return
	}
	rows, err := m.db.QueryContext(r.Context(), `
		SELECT rating, comment, created_at FROM marketplace_reviews
		WHERE offer_id = $1 ORDER BY created_at DESC LIMIT 50`, o.ID)
	if err != nil {
		writeJSONError(w, http.StatusInternalServerError, "review query failed")
		return
	}
	defer rows.Close()
	reviews := []offerReview{}
	for rows.Next() {
		var rv offerReview
		if err := rows.Scan(&rv.Rating, &rv.Comment, &rv.CreatedAt); err != nil {
			writeJSONError(w, http.StatusInternalServerError, "review scan failed")
			return
		}
		reviews = append(reviews, rv)
	}
	one := []offerView{o}
	attachNodes(one, marketplaceNodeProfiles(m.db, m.vmManager, m.storagePath, false))
	writeJSON(w, http.StatusOK, offerDetail{offerView: one[0], Reviews: reviews})
}

func normalizeOfferInput(in *offerInput) {
	in.NodeID = strings.TrimSpace(in.NodeID)
	in.Title = strings.TrimSpace(in.Title)
	in.Description = strings.TrimSpace(in.Description)
	tags := make([]string, 0, len(in.Tags))
	for _, t := range in.Tags {
		tags = append(tags, strings.TrimSpace(t))
	}
	in.Tags = tags
}

func (m *marketplace) createOffer(w http.ResponseWriter, r *http.Request) {
	if !mpIsOperator(r.Context()) {
		writeJSONError(w, http.StatusForbidden, "operator role required")
		return
	}
	orgID, _, ok := m.caller(w, r)
	if !ok {
		return
	}
	var in offerInput
	if !decodeBody(w, r, &in) {
		return
	}
	normalizeOfferInput(&in)
	if err := validateOfferInput(in); err != nil {
		writeJSONError(w, http.StatusBadRequest, err.Error())
		return
	}
	ctx := r.Context()
	op, found, err := m.loadOperator(ctx, orgID)
	if err != nil {
		writeJSONError(w, http.StatusInternalServerError, "operator query failed")
		return
	}
	if !found {
		writeJSONError(w, http.StatusForbidden, "organization is not a marketplace operator")
		return
	}
	if op.Status != "active" {
		writeJSONError(w, http.StatusForbidden, "operator is suspended")
		return
	}
	var nodeOwner string
	err = m.db.QueryRowContext(ctx,
		`SELECT operator_organization_id::text FROM marketplace_nodes WHERE node_id = $1`, in.NodeID).Scan(&nodeOwner)
	if err != nil && !errors.Is(err, sql.ErrNoRows) {
		writeJSONError(w, http.StatusInternalServerError, "node query failed")
		return
	}
	if nodeOwner != orgID {
		writeJSONError(w, http.StatusForbidden, "node is not assigned to your organization")
		return
	}
	var id string
	if err := m.db.QueryRowContext(ctx, `
		INSERT INTO marketplace_offers
			(operator_organization_id, node_id, title, description, tags,
			 usd_per_vcpu_hour, usd_per_gb_egress, usd_per_migration, max_vcpus, max_memory_mb, max_disk_gb)
		VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11)
		RETURNING id::text`,
		orgID, in.NodeID, in.Title, in.Description, pq.Array(in.Tags),
		in.USDPerVCPUHour, in.USDPerGBEgress, in.USDPerMigration, in.MaxVCPUs, in.MaxMemoryMB, in.MaxDiskGB).Scan(&id); err != nil {
		writeJSONError(w, http.StatusInternalServerError, "offer create failed")
		return
	}
	m.answerOffer(w, r, id, http.StatusCreated)
}

// answerOffer writes one offer view with live node figures.
func (m *marketplace) answerOffer(w http.ResponseWriter, r *http.Request, id string, status int) {
	o, found, err := m.loadOffer(r.Context(), id)
	if err != nil || !found {
		writeJSONError(w, http.StatusInternalServerError, "offer read failed")
		return
	}
	one := []offerView{o}
	attachNodes(one, marketplaceNodeProfiles(m.db, m.vmManager, m.storagePath, false))
	writeJSON(w, status, one[0])
}

func (m *marketplace) updateOffer(w http.ResponseWriter, r *http.Request) {
	if !mpIsOperator(r.Context()) {
		writeJSONError(w, http.StatusForbidden, "operator role required")
		return
	}
	orgID, _, ok := m.caller(w, r)
	if !ok {
		return
	}
	id := mux.Vars(r)["id"]
	var in offerInput
	if !decodeBody(w, r, &in) {
		return
	}
	normalizeOfferInput(&in)
	if err := validateOfferInput(in); err != nil {
		writeJSONError(w, http.StatusBadRequest, err.Error())
		return
	}
	if !isUUID(id) {
		writeJSONError(w, http.StatusNotFound, "offer not found")
		return
	}
	// Existing orders keep their own price snapshot; only new orders see this.
	res, err := m.db.ExecContext(r.Context(), `
		UPDATE marketplace_offers
		SET title = $3, description = $4, tags = $5,
		    usd_per_vcpu_hour = $6, usd_per_gb_egress = $7, usd_per_migration = $8,
		    max_vcpus = $9, max_memory_mb = $10, max_disk_gb = $11, updated_at = NOW()
		WHERE id = $1 AND operator_organization_id = $2`,
		id, orgID, in.Title, in.Description, pq.Array(in.Tags),
		in.USDPerVCPUHour, in.USDPerGBEgress, in.USDPerMigration, in.MaxVCPUs, in.MaxMemoryMB, in.MaxDiskGB)
	if err != nil {
		writeJSONError(w, http.StatusInternalServerError, "offer update failed")
		return
	}
	if n, _ := res.RowsAffected(); n == 0 {
		writeJSONError(w, http.StatusNotFound, "offer not found")
		return
	}
	m.answerOffer(w, r, id, http.StatusOK)
}

// offerStatusMoveAllowed is the offer lifecycle: draft->active,
// active<->paused, and any state except retired -> retired.
func offerStatusMoveAllowed(from, to string) bool {
	switch {
	case to == "retired":
		return from != "retired"
	case from == "draft" && to == "active":
		return true
	case from == "active" && to == "paused", from == "paused" && to == "active":
		return true
	}
	return false
}

func (m *marketplace) setOfferStatus(w http.ResponseWriter, r *http.Request) {
	// Role first: a viewer is refused before the body is even read.
	if !mpIsOperator(r.Context()) {
		writeJSONError(w, http.StatusForbidden, "operator role required")
		return
	}
	id := mux.Vars(r)["id"]
	var in struct {
		Status string `json:"status"`
	}
	if !decodeBody(w, r, &in) {
		return
	}
	switch in.Status {
	case "draft", "active", "paused", "retired":
	default:
		writeJSONError(w, http.StatusBadRequest, "status must be draft, active, paused or retired")
		return
	}
	if !isUUID(id) {
		writeJSONError(w, http.StatusNotFound, "offer not found")
		return
	}
	ctx := r.Context()
	var owner, from string
	err := m.db.QueryRowContext(ctx,
		`SELECT operator_organization_id::text, status FROM marketplace_offers WHERE id = $1`, id).Scan(&owner, &from)
	if errors.Is(err, sql.ErrNoRows) {
		writeJSONError(w, http.StatusNotFound, "offer not found")
		return
	}
	if err != nil {
		writeJSONError(w, http.StatusInternalServerError, "offer query failed")
		return
	}
	admin := mpIsAdmin(ctx)
	orgID, _, ok := m.caller(w, r)
	if !ok {
		return
	}
	isOwner := orgID == owner
	switch {
	case isOwner:
	case admin:
		// An admin moderates other operators' offers by pausing them only.
		if in.Status != "paused" {
			writeJSONError(w, http.StatusForbidden, "admins may only pause another operator's offer")
			return
		}
	default:
		writeJSONError(w, http.StatusNotFound, "offer not found")
		return
	}
	if !offerStatusMoveAllowed(from, in.Status) {
		writeJSONError(w, http.StatusConflict, "offer cannot move from "+from+" to "+in.Status)
		return
	}
	res, err := m.db.ExecContext(ctx,
		`UPDATE marketplace_offers SET status = $2, updated_at = NOW() WHERE id = $1 AND status = $3`,
		id, in.Status, from)
	if err != nil {
		writeJSONError(w, http.StatusInternalServerError, "offer status update failed")
		return
	}
	if n, _ := res.RowsAffected(); n == 0 {
		writeJSONError(w, http.StatusConflict, "offer status changed concurrently")
		return
	}
	m.answerOffer(w, r, id, http.StatusOK)
}
