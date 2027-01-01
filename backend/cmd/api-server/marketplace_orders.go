package main

// Marketplace orders: a buyer rents a KVM guest on an offer's node. The order
// snapshots the offer's prices and the platform take rate, the guest is
// created through the same local-or-peer create path fabric jobs use, and the
// order follows the guest's life (refreshed on read) until it is cancelled or
// the guest is gone. Orders are KVM guests only: native-command jobs stay
// admin-only.

import (
	"context"
	"database/sql"
	"errors"
	"fmt"
	"log"
	"net/http"
	"strings"
	"time"
	"unicode/utf8"

	"github.com/gorilla/mux"
	core_vm "github.com/khryptorgraphics/novacron/backend/core/vm"
)

// createOrderVM creates and starts an order's guest on the offer's node. A
// package variable so tests can replace the real create path.
var createOrderVM = createAndStartJobVM

// orderVMStatus reports the driver-truth state of an order's guest on its
// node, bounded by ctx. A package variable so tests can fake the fabric.
var orderVMStatus = func(ctx context.Context, vmManager *core_vm.VMManager, nodeID, vmID string) (remoteVMStatus, error) {
	if nodeID == selfNodeID() {
		return localVMStatus(vmManager, vmID), nil
	}
	addr := orderNodeAddr(vmManager, nodeID)
	if addr == "" {
		return remoteVMStatus{}, fmt.Errorf("no address for node %s", nodeID)
	}
	return fetchRemoteJobStatus(ctx, nodeID, addr, vmID)
}

// orderVMControl stops, starts or deletes an order's guest on its node. A
// local delete also retires this node's vms row; a peer's vm-delete RPC does
// the same on the peer. A package variable so tests can fake the fabric.
var orderVMControl = func(ctx context.Context, db *sql.DB, vmManager *core_vm.VMManager, nodeID, vmID, action string) error {
	if nodeID == selfNodeID() {
		if vmManager == nil {
			return errors.New("no vm manager on this node")
		}
		switch action {
		case "stop":
			return vmManager.StopVM(ctx, vmID)
		case "start":
			return vmManager.StartVM(ctx, vmID)
		case "delete":
			if err := vmManager.DeleteVM(ctx, vmID); err != nil {
				return err
			}
			if db != nil {
				if _, err := db.ExecContext(ctx, `DELETE FROM vms WHERE id = $1 AND node_id = $2`, vmID, selfNodeID()); err != nil {
					return fmt.Errorf("vm deleted but row cleanup failed: %w", err)
				}
			}
			return nil
		}
		return fmt.Errorf("unknown action %q", action)
	}
	addr := orderNodeAddr(vmManager, nodeID)
	if addr == "" {
		return fmt.Errorf("no address for node %s", nodeID)
	}
	switch action {
	case "stop":
		return cancelRemoteJob(nodeID, addr, vmID)
	case "start":
		return startRemoteJob(nodeID, addr, vmID)
	case "delete":
		return deleteRemoteJob(nodeID, addr, vmID)
	}
	return fmt.Errorf("unknown action %q", action)
}

func orderNodeAddr(vmManager *core_vm.VMManager, nodeID string) string {
	if vmManager == nil {
		return ""
	}
	return vmManager.MigrationPeers()[nodeID]
}

type marketplaceOrder struct {
	ID                  string     `json:"id"`
	OfferID             string     `json:"offer_id"`
	OfferTitle          string     `json:"offer_title"`
	NodeID              string     `json:"node_id"`
	BuyerOrganizationID string     `json:"buyer_organization_id"`
	Name                string     `json:"name"`
	VCPUs               int        `json:"vcpus"`
	MemoryMB            int        `json:"memory_mb"`
	DiskGB              int        `json:"disk_gb"`
	Image               string     `json:"image"`
	VMID                string     `json:"vm_id"`
	USDPerVCPUHour      float64    `json:"usd_per_vcpu_hour"`
	USDPerGBEgress      float64    `json:"usd_per_gb_egress"`
	USDPerMigration     float64    `json:"usd_per_migration"`
	TakeRate            float64    `json:"take_rate"`
	Status              string     `json:"status"`
	Error               string     `json:"error"`
	Reviewed            bool       `json:"reviewed"`
	CreatedAt           time.Time  `json:"created_at"`
	StartedAt           *time.Time `json:"started_at"`
	EndedAt             *time.Time `json:"ended_at"`
	VMState             string     `json:"vm_state"`
	// VMStateStale is set when the guest's node was not asked (known down,
	// or the list's refresh budget ran out): status is the stored one.
	VMStateStale bool `json:"vm_state_stale,omitempty"`

	operatorOrg string
}

// Order statements. Each SELECT list is the column order scanOrder reads;
// the lists are newest first, one page ($n LIMIT, $n+1 OFFSET).
const (
	sqlOrderByID = `
	SELECT o.id::text, o.offer_id::text, f.title, f.node_id, f.operator_organization_id::text,
	       o.buyer_organization_id::text, o.name, o.vcpus, o.memory_mb, o.disk_gb, o.image,
	       COALESCE(o.vm_id::text, ''), o.usd_per_vcpu_hour, o.usd_per_gb_egress, o.usd_per_migration,
	       o.take_rate, o.status, o.error, (rv.id IS NOT NULL), o.created_at, o.started_at, o.ended_at
	FROM marketplace_orders o
	JOIN marketplace_offers f ON f.id = o.offer_id
	LEFT JOIN marketplace_reviews rv ON rv.order_id = o.id
	WHERE o.id = $1`
	sqlOrdersPage = `
	SELECT o.id::text, o.offer_id::text, f.title, f.node_id, f.operator_organization_id::text,
	       o.buyer_organization_id::text, o.name, o.vcpus, o.memory_mb, o.disk_gb, o.image,
	       COALESCE(o.vm_id::text, ''), o.usd_per_vcpu_hour, o.usd_per_gb_egress, o.usd_per_migration,
	       o.take_rate, o.status, o.error, (rv.id IS NOT NULL), o.created_at, o.started_at, o.ended_at
	FROM marketplace_orders o
	JOIN marketplace_offers f ON f.id = o.offer_id
	LEFT JOIN marketplace_reviews rv ON rv.order_id = o.id
	ORDER BY o.created_at DESC, o.id LIMIT $1 OFFSET $2`
	sqlBuyerOrdersPage = `
	SELECT o.id::text, o.offer_id::text, f.title, f.node_id, f.operator_organization_id::text,
	       o.buyer_organization_id::text, o.name, o.vcpus, o.memory_mb, o.disk_gb, o.image,
	       COALESCE(o.vm_id::text, ''), o.usd_per_vcpu_hour, o.usd_per_gb_egress, o.usd_per_migration,
	       o.take_rate, o.status, o.error, (rv.id IS NOT NULL), o.created_at, o.started_at, o.ended_at
	FROM marketplace_orders o
	JOIN marketplace_offers f ON f.id = o.offer_id
	LEFT JOIN marketplace_reviews rv ON rv.order_id = o.id
	WHERE o.buyer_organization_id = $1
	ORDER BY o.created_at DESC, o.id LIMIT $2 OFFSET $3`
	sqlOperatorOrdersPage = `
	SELECT o.id::text, o.offer_id::text, f.title, f.node_id, f.operator_organization_id::text,
	       o.buyer_organization_id::text, o.name, o.vcpus, o.memory_mb, o.disk_gb, o.image,
	       COALESCE(o.vm_id::text, ''), o.usd_per_vcpu_hour, o.usd_per_gb_egress, o.usd_per_migration,
	       o.take_rate, o.status, o.error, (rv.id IS NOT NULL), o.created_at, o.started_at, o.ended_at
	FROM marketplace_orders o
	JOIN marketplace_offers f ON f.id = o.offer_id
	LEFT JOIN marketplace_reviews rv ON rv.order_id = o.id
	WHERE f.operator_organization_id = $1
	ORDER BY o.created_at DESC, o.id LIMIT $2 OFFSET $3`
)

func scanOrder(s rowScanner) (marketplaceOrder, error) {
	var o marketplaceOrder
	var started, ended sql.NullTime
	err := s.Scan(&o.ID, &o.OfferID, &o.OfferTitle, &o.NodeID, &o.operatorOrg,
		&o.BuyerOrganizationID, &o.Name, &o.VCPUs, &o.MemoryMB, &o.DiskGB, &o.Image,
		&o.VMID, &o.USDPerVCPUHour, &o.USDPerGBEgress, &o.USDPerMigration,
		&o.TakeRate, &o.Status, &o.Error, &o.Reviewed, &o.CreatedAt, &started, &ended)
	if started.Valid {
		t := started.Time
		o.StartedAt = &t
	}
	if ended.Valid {
		t := ended.Time
		o.EndedAt = &t
	}
	return o, err
}

func (m *marketplace) loadOrder(ctx context.Context, id string) (marketplaceOrder, bool, error) {
	if !isUUID(id) {
		return marketplaceOrder{}, false, nil
	}
	o, err := scanOrder(m.db.QueryRowContext(ctx, sqlOrderByID, id))
	if errors.Is(err, sql.ErrNoRows) {
		return o, false, nil
	}
	return o, err == nil, err
}

// refreshOrder reconciles an active order with its guest: a guest its node no
// longer has ends the order as completed; an unreachable node leaves the
// order unchanged and reports vm_state "unreachable". fetchCtx bounds the call
// to the guest's node; ctx bounds the order update.
func (m *marketplace) refreshOrder(ctx, fetchCtx context.Context, o *marketplaceOrder) error {
	if o.Status != "active" || o.VMID == "" {
		return nil
	}
	st, err := orderVMStatus(fetchCtx, m.vmManager, o.NodeID, o.VMID)
	if err != nil {
		o.VMState, o.VMStateStale = "unreachable", true
		return err
	}
	o.VMState = st.State
	if st.State == "unknown" && st.Error == "vm not found on this node" {
		var ended time.Time
		err := m.db.QueryRowContext(ctx, `
			UPDATE marketplace_orders SET status = 'completed', ended_at = NOW()
			WHERE id = $1 AND status = 'active' RETURNING ended_at`, o.ID).Scan(&ended)
		if err == nil {
			o.Status, o.EndedAt = "completed", &ended
		}
	}
	return nil
}

// refreshOrders refreshes the active orders through refreshFromNodes: within
// peerRefreshBudget, at most peerRefreshPerNode calls per node, nodes known
// down not asked. Orders not refreshed keep their stored state with
// vm_state_stale set.
func (m *marketplace) refreshOrders(ctx context.Context, orders []marketplaceOrder) {
	var active []*marketplaceOrder
	var nodeOf []string
	for i := range orders {
		if orders[i].Status == "active" && orders[i].VMID != "" {
			active = append(active, &orders[i])
			nodeOf = append(nodeOf, orders[i].NodeID)
		}
	}
	var peers map[string]string
	if m.vmManager != nil {
		peers = m.vmManager.MigrationPeers()
	}
	refreshFromNodes(ctx, peers, nodeOf,
		func(fetchCtx context.Context, i int) error { return m.refreshOrder(ctx, fetchCtx, active[i]) },
		func(i int) { active[i].VMState, active[i].VMStateStale = "unreachable", true })
}

// refreshOne refreshes one order within the same budget as a list.
func (m *marketplace) refreshOne(ctx context.Context, o *marketplaceOrder) {
	one := []marketplaceOrder{*o}
	m.refreshOrders(ctx, one)
	*o = one[0]
}

func (m *marketplace) registerOrderRoutes(r *mux.Router) {
	r.HandleFunc("/orders", m.createOrder).Methods(http.MethodPost)
	r.HandleFunc("/orders", m.listOrders).Methods(http.MethodGet)
	r.HandleFunc("/orders/{id}", m.getOrder).Methods(http.MethodGet)
	r.HandleFunc("/orders/{id}/stop", m.orderAction("stop")).Methods(http.MethodPost)
	r.HandleFunc("/orders/{id}/start", m.orderAction("start")).Methods(http.MethodPost)
	r.HandleFunc("/orders/{id}/cancel", m.cancelOrder).Methods(http.MethodPost)
	r.HandleFunc("/orders/{id}/review", m.reviewOrder).Methods(http.MethodPost)
}

type orderInput struct {
	OfferID    string `json:"offer_id"`
	Name       string `json:"name"`
	VCPUs      int    `json:"vcpus"`
	MemoryMB   int    `json:"memory_mb"`
	DiskSizeGB int    `json:"disk_size_gb"`
	Image      string `json:"image"`
}

func (m *marketplace) createOrder(w http.ResponseWriter, r *http.Request) {
	if !mpIsOperator(r.Context()) {
		writeJSONError(w, http.StatusForbidden, "operator role required")
		return
	}
	buyerOrg, userID, ok := m.caller(w, r)
	if !ok {
		return
	}
	var in orderInput
	if !decodeBody(w, r, &in) {
		return
	}
	in.Name, in.Image, in.OfferID = strings.TrimSpace(in.Name), strings.TrimSpace(in.Image), strings.TrimSpace(in.OfferID)
	if !runeLenBetween(in.Name, 1, 64) || in.VCPUs <= 0 || in.MemoryMB <= 0 || in.DiskSizeGB <= 0 {
		writeJSONError(w, http.StatusBadRequest, "name (1 to 64 characters), vcpus, memory_mb and disk_size_gb (> 0) are required")
		return
	}
	// The image is a file name in the offer node's images directory.
	if in.Image != "" && !validImageName(in.Image) {
		writeJSONError(w, http.StatusBadRequest, errInvalidImage.Error())
		return
	}
	ctx := r.Context()

	// 1. The offer is listed (active offer of an active operator).
	offer, found, err := m.loadOffer(ctx, in.OfferID)
	if err != nil {
		writeJSONError(w, http.StatusInternalServerError, "offer query failed")
		return
	}
	if !found || !offer.publiclyListed() {
		writeJSONError(w, http.StatusNotFound, "offer not found")
		return
	}
	// 2. The request fits the offer's maxima.
	if in.VCPUs > offer.MaxVCPUs || in.MemoryMB > offer.MaxMemoryMB || in.DiskSizeGB > offer.MaxDiskGB {
		writeJSONError(w, http.StatusBadRequest, fmt.Sprintf("request exceeds the offer maxima (%d vCPUs, %d MB, %d GB)",
			offer.MaxVCPUs, offer.MaxMemoryMB, offer.MaxDiskGB))
		return
	}
	// 3. The offer's node is up, 4. and has room right now.
	var node *nodeProfile
	for _, p := range marketplaceNodeProfiles(m.db, m.vmManager, m.storagePath, true) {
		if p.NodeID == offer.NodeID {
			pp := p
			node = &pp
			break
		}
	}
	if node == nil || !node.Reachable {
		writeJSONError(w, http.StatusServiceUnavailable, "offer node is not reachable")
		return
	}
	// The offer node may be in maintenance.
	if refuseOutOfService(w, m.db, node.NodeID, node.DrainState) {
		return
	}
	if node.memAvailMB() < int64(in.MemoryMB) || node.StorageFreeGB < int64(in.DiskSizeGB) {
		writeJSONError(w, http.StatusConflict, "offer node has no capacity")
		return
	}

	// The offer node builds the disk: when that is this node, resolve the
	// image here (before the order exists); a peer resolves it on dispatch.
	spec := clusterCreateSpec{
		Name: in.Name, VCPUs: in.VCPUs, MemoryMB: in.MemoryMB, DiskSizeGB: in.DiskSizeGB, Image: in.Image,
		OwnerID: userID, OrganizationID: buyerOrg,
	}
	if node.Addr == "" || node.NodeID == selfNodeID() {
		if err := resolveSpecImage(m.storagePath, &spec); err != nil {
			writeJSONError(w, http.StatusBadRequest, err.Error())
			return
		}
	}

	// The price snapshot is copied from the offer row inside the INSERT, so a
	// concurrent price edit cannot split the order between two price cards.
	var orderID string
	if err := m.db.QueryRowContext(ctx, `
		INSERT INTO marketplace_orders
			(offer_id, buyer_organization_id, buyer_user_id, name, vcpus, memory_mb, disk_gb, image,
			 usd_per_vcpu_hour, usd_per_gb_egress, usd_per_migration, take_rate)
		SELECT f.id, $2, (SELECT u.id FROM users u WHERE u.id = NULLIF($3, '')::uuid), $4, $5, $6, $7, $8,
		       f.usd_per_vcpu_hour, f.usd_per_gb_egress, f.usd_per_migration, $9
		FROM marketplace_offers f WHERE f.id = $1
		RETURNING id::text`,
		offer.ID, buyerOrg, userID, in.Name, in.VCPUs, in.MemoryMB, in.DiskSizeGB, in.Image,
		marketplaceTakeRate()).Scan(&orderID); err != nil {
		writeJSONError(w, http.StatusInternalServerError, "order create failed")
		return
	}

	extendWriteDeadline(w, vmCreateTimeout())
	createCtx, cancel := context.WithTimeout(ctx, vmCreateTimeout())
	spec.Tags = map[string]interface{}{"marketplace_order_id": orderID}
	vmID, cerr := createOrderVM(createCtx, m.db, m.vmManager, node.NodeCapacity, spec)
	cancel()

	// Bookkeeping outlives a client that hung up mid-create.
	bctx, bcancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer bcancel()
	if cerr != nil {
		_, _ = m.db.ExecContext(bctx,
			`UPDATE marketplace_orders SET status = 'failed', error = $2, ended_at = NOW() WHERE id = $1`,
			orderID, cerr.Error())
		log.Printf("marketplace: order %s guest create failed: %s", orderID, logSafe(cerr.Error()))
		var maintenance *outOfServiceError
		if errors.As(cerr, &maintenance) {
			writeJSONError(w, http.StatusConflict, maintenance.Error()+"; the order is marked failed")
			return
		}
		var perr *peerRejection
		if errors.As(cerr, &perr) && perr.Status >= 400 && perr.Status < 500 && perr.Status != http.StatusForbidden && perr.Message != "" {
			writeJSONError(w, perr.Status, perr.Message+"; the order is marked failed")
			return
		}
		writeJSONError(w, http.StatusBadGateway, "order guest could not be created; the order is marked failed")
		return
	}
	if _, err := m.db.ExecContext(bctx, `
		UPDATE marketplace_orders SET vm_id = $2::uuid, status = 'active', started_at = NOW()
		WHERE id = $1`, orderID, vmID); err != nil {
		writeJSONError(w, http.StatusInternalServerError, "order activation failed")
		return
	}
	o, _, err := m.loadOrder(bctx, orderID)
	if err != nil {
		writeJSONError(w, http.StatusInternalServerError, "order read failed")
		return
	}
	m.refreshOne(bctx, &o)
	writeJSON(w, http.StatusCreated, o)
}

// listOrders answers ?role=buyer (default: the caller organization's
// purchases) or ?role=operator (orders on the caller's offers). An admin with
// no role, or role=all, sees every order.
func (m *marketplace) listOrders(w http.ResponseWriter, r *http.Request) {
	ctx := r.Context()
	role := strings.TrimSpace(r.URL.Query().Get("role"))
	query := sqlOrdersPage
	args := []interface{}{}
	switch {
	case mpIsAdmin(ctx) && (role == "" || role == "all"):
	case role == "" || role == "buyer" || role == "operator":
		orgID, _, ok := m.caller(w, r)
		if !ok {
			return
		}
		args = append(args, orgID)
		if role == "operator" {
			query = sqlOperatorOrdersPage
		} else {
			query = sqlBuyerOrdersPage
		}
	default:
		writeJSONError(w, http.StatusBadRequest, `role must be "buyer" or "operator"`)
		return
	}
	limit, offset, ok := marketplacePage(w, r)
	if !ok {
		return
	}
	args = append(args, limit+1, offset)
	rows, err := m.db.QueryContext(ctx, query, args...)
	if err != nil {
		writeJSONError(w, http.StatusInternalServerError, "order query failed")
		return
	}
	orders := []marketplaceOrder{}
	for rows.Next() {
		o, err := scanOrder(rows)
		if err != nil {
			rows.Close()
			writeJSONError(w, http.StatusInternalServerError, "order scan failed")
			return
		}
		orders = append(orders, o)
	}
	rows.Close()
	hasMore := len(orders) > limit
	if hasMore {
		orders = orders[:limit]
	}
	m.refreshOrders(ctx, orders)
	writeJSON(w, http.StatusOK, pageBody("orders", orders, limit, offset, hasMore))
}

// orderFor loads an order and the caller's relation to it. ok=false has been
// answered: another organization's order is 404.
func (m *marketplace) orderFor(w http.ResponseWriter, r *http.Request) (o marketplaceOrder, isBuyer, isAdmin, ok bool) {
	ctx := r.Context()
	o, found, err := m.loadOrder(ctx, mux.Vars(r)["id"])
	if err != nil {
		writeJSONError(w, http.StatusInternalServerError, "order query failed")
		return o, false, false, false
	}
	if !found {
		writeJSONError(w, http.StatusNotFound, "order not found")
		return o, false, false, false
	}
	isAdmin = mpIsAdmin(ctx)
	var orgID string
	if isAdmin {
		// An admin sees every order; its own organization only decides
		// whether it is also the buyer.
		orgID, _, _ = callerOrganization(ctx, m.db)
	} else if orgID, _, ok = m.caller(w, r); !ok {
		return o, false, false, false
	}
	isBuyer = orgID == o.BuyerOrganizationID
	if !isBuyer && !isAdmin && orgID != o.operatorOrg {
		writeJSONError(w, http.StatusNotFound, "order not found")
		return o, false, false, false
	}
	return o, isBuyer, isAdmin, true
}

func (m *marketplace) getOrder(w http.ResponseWriter, r *http.Request) {
	o, _, _, ok := m.orderFor(w, r)
	if !ok {
		return
	}
	m.refreshOne(r.Context(), &o)
	writeJSON(w, http.StatusOK, o)
}

// controlTarget loads an order the caller may control (buyer organization or
// admin, operator role) and that is active. ok=false has been answered.
func (m *marketplace) controlTarget(w http.ResponseWriter, r *http.Request) (marketplaceOrder, bool) {
	if !mpIsOperator(r.Context()) {
		writeJSONError(w, http.StatusForbidden, "operator role required")
		return marketplaceOrder{}, false
	}
	o, isBuyer, isAdmin, ok := m.orderFor(w, r)
	if !ok {
		return o, false
	}
	if !isBuyer && !isAdmin {
		writeJSONError(w, http.StatusForbidden, "only the buyer organization may control this order")
		return o, false
	}
	if o.Status != "active" || o.VMID == "" {
		writeJSONError(w, http.StatusConflict, "order is not active")
		return o, false
	}
	return o, true
}

func (m *marketplace) orderAction(action string) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		o, ok := m.controlTarget(w, r)
		if !ok {
			return
		}
		extendWriteDeadline(w, 60*time.Second)
		ctx, cancel := context.WithTimeout(r.Context(), 60*time.Second)
		defer cancel()
		if err := orderVMControl(ctx, m.db, m.vmManager, o.NodeID, o.VMID, action); err != nil {
			log.Printf("marketplace: order %s %s failed: %s", o.ID, action, logSafe(err.Error()))
			writeJSONError(w, http.StatusBadGateway, action+" failed on the order's node")
			return
		}
		m.refreshOne(ctx, &o)
		writeJSON(w, http.StatusOK, o)
	}
}

func (m *marketplace) cancelOrder(w http.ResponseWriter, r *http.Request) {
	o, ok := m.controlTarget(w, r)
	if !ok {
		return
	}
	extendWriteDeadline(w, 60*time.Second)
	ctx, cancel := context.WithTimeout(r.Context(), 60*time.Second)
	defer cancel()
	if err := orderVMControl(ctx, m.db, m.vmManager, o.NodeID, o.VMID, "delete"); err != nil {
		log.Printf("marketplace: order %s cancel failed: %s", o.ID, logSafe(err.Error()))
		writeJSONError(w, http.StatusBadGateway, "cancel failed on the order's node")
		return
	}
	bctx, bcancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer bcancel()
	res, err := m.db.ExecContext(bctx, `
		UPDATE marketplace_orders SET status = 'cancelled', ended_at = NOW()
		WHERE id = $1 AND status = 'active'`, o.ID)
	if err != nil {
		writeJSONError(w, http.StatusInternalServerError, "order cancel failed")
		return
	}
	if n, _ := res.RowsAffected(); n == 0 {
		writeJSONError(w, http.StatusConflict, "order is not active")
		return
	}
	o, _, err = m.loadOrder(bctx, o.ID)
	if err != nil {
		writeJSONError(w, http.StatusInternalServerError, "order read failed")
		return
	}
	writeJSON(w, http.StatusOK, o)
}

func (m *marketplace) reviewOrder(w http.ResponseWriter, r *http.Request) {
	var in struct {
		Rating  int    `json:"rating"`
		Comment string `json:"comment"`
	}
	if !decodeBody(w, r, &in) {
		return
	}
	in.Comment = strings.TrimSpace(in.Comment)
	if in.Rating < 1 || in.Rating > 5 || utf8.RuneCountInString(in.Comment) > 2000 {
		writeJSONError(w, http.StatusBadRequest, "rating must be 1 to 5 and comment at most 2000 characters")
		return
	}
	o, isBuyer, _, ok := m.orderFor(w, r)
	if !ok {
		return
	}
	if !isBuyer {
		writeJSONError(w, http.StatusForbidden, "only the buyer organization may review this order")
		return
	}
	if o.StartedAt == nil || (o.Status != "completed" && o.Status != "cancelled") {
		writeJSONError(w, http.StatusConflict, "only an order that ran and has ended can be reviewed")
		return
	}
	var rv offerReview
	err := m.db.QueryRowContext(r.Context(), `
		INSERT INTO marketplace_reviews (order_id, offer_id, reviewer_organization_id, rating, comment)
		VALUES ($1, $2, $3, $4, $5)
		ON CONFLICT (order_id) DO NOTHING
		RETURNING rating, comment, created_at`,
		o.ID, o.OfferID, o.BuyerOrganizationID, in.Rating, in.Comment).Scan(&rv.Rating, &rv.Comment, &rv.CreatedAt)
	switch {
	case errors.Is(err, sql.ErrNoRows):
		writeJSONError(w, http.StatusConflict, "order has already been reviewed")
	case err != nil:
		writeJSONError(w, http.StatusInternalServerError, "review failed")
	default:
		writeJSON(w, http.StatusCreated, rv)
	}
}
