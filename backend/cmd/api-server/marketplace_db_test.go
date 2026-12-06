package main

// Real-Postgres tests for every marketplace statement (sqlmock only matches
// statement prefixes). Each runs against a fresh database with every
// migration applied (openTestDB) and skips when postgres is unreachable.

import (
	"context"
	"database/sql"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/google/uuid"
	"github.com/gorilla/mux"
)

// seedMarketplaceDB opens a migrated database holding organizations A and B
// with one user each.
func seedMarketplaceDB(t *testing.T) *sql.DB {
	t.Helper()
	db := openTestDB(t)
	for _, s := range []struct{ org, user, name string }{{mpOrgA, mpUserA, "a"}, {mpOrgB, mpUserB, "b"}} {
		if _, err := db.Exec(`INSERT INTO organizations (id, name, slug) VALUES ($1, $2, $3)`, s.org, "Org "+s.name, "org-"+s.name); err != nil {
			t.Fatalf("seed org: %v", err)
		}
		if _, err := db.Exec(`INSERT INTO users (id, email, username, password_hash, organization_id) VALUES ($1, $2, $3, 'x', $4)`,
			s.user, s.name+"@example.test", "user-"+s.name, s.org); err != nil {
			t.Fatalf("seed user: %v", err)
		}
	}
	return db
}

// seedListedOffer registers orgB as an operator owning node fab-b with one
// active offer priced at $1 per vCPU hour, and returns the offer id.
func seedListedOffer(t *testing.T, db *sql.DB, stripeAccount string) string {
	t.Helper()
	if _, err := db.Exec(`INSERT INTO marketplace_operators (organization_id, display_name, stripe_account_id) VALUES ($1, 'Beta Compute', $2)`,
		mpOrgB, stripeAccount); err != nil {
		t.Fatalf("seed operator: %v", err)
	}
	if _, err := db.Exec(`INSERT INTO marketplace_nodes (node_id, operator_organization_id) VALUES ('fab-b', $1)`, mpOrgB); err != nil {
		t.Fatalf("seed node: %v", err)
	}
	var id string
	if err := db.QueryRow(`
		INSERT INTO marketplace_offers (operator_organization_id, node_id, title, tags, usd_per_vcpu_hour, max_vcpus, max_memory_mb, max_disk_gb, status)
		VALUES ($1, 'fab-b', 'Beta box', '{eu}', 1.0, 4, 4096, 40, 'active') RETURNING id::text`, mpOrgB).Scan(&id); err != nil {
		t.Fatalf("seed offer: %v", err)
	}
	return id
}

func mustCode(t *testing.T, label string, code, want int, body map[string]interface{}) {
	t.Helper()
	if code != want {
		t.Fatalf("%s = %d %v, want %d", label, code, body, want)
	}
}

func TestMarketplaceDBOperatorsNodesOffers(t *testing.T) {
	db := seedMarketplaceDB(t)
	fakeFabric(t, fabricNode("fab-x", 8192, 1024, 50, true))
	opA := newMarketplaceRouter(t, db, "operator", mpUserA)
	admin := newMarketplaceRouter(t, db, "admin", mpUserB)
	viewerB := newMarketplaceRouter(t, db, "viewer", mpUserB)

	code, body := mpCall(t, opA, http.MethodPost, "/api/marketplace/operators", `{"display_name":"Acme Compute","contact_email":"ops@acme.test"}`)
	mustCode(t, "register", code, http.StatusCreated, body)
	if body["status"] != "active" || body["organization_id"] != mpOrgA {
		t.Fatalf("registered operator = %v", body)
	}
	code, body = mpCall(t, opA, http.MethodPost, "/api/marketplace/operators", `{"display_name":"Acme Compute"}`)
	mustCode(t, "repeat register", code, http.StatusConflict, body)
	code, body = mpCall(t, opA, http.MethodPut, "/api/marketplace/operators/me",
		`{"display_name":"Acme Two","description":"GPUs","stripe_account_id":"acct_123"}`)
	mustCode(t, "update operator", code, http.StatusOK, body)
	if body["display_name"] != "Acme Two" || body["stripe_account_id"] != "acct_123" {
		t.Fatalf("updated operator = %v", body)
	}
	code, body = mpCall(t, opA, http.MethodGet, "/api/marketplace/operators/me", "")
	mustCode(t, "operators/me", code, http.StatusOK, body)
	code, body = mpCall(t, admin, http.MethodGet, "/api/marketplace/operators", "")
	mustCode(t, "list operators", code, http.StatusOK, body)
	if ops, _ := body["operators"].([]interface{}); len(ops) != 1 {
		t.Fatalf("operators = %v, want one", body)
	}

	// Node assignment.
	code, body = mpCall(t, admin, http.MethodPut, "/api/marketplace/nodes/fab-x", `{"operator_organization_id":"`+mpOrgA+`"}`)
	mustCode(t, "assign node", code, http.StatusOK, body)
	if body["operator_name"] != "Acme Two" || body["reachable"] != true {
		t.Fatalf("assigned node = %v", body)
	}
	code, body = mpCall(t, opA, http.MethodGet, "/api/marketplace/nodes", "")
	mustCode(t, "own nodes", code, http.StatusOK, body)
	if nodes, _ := body["nodes"].([]interface{}); len(nodes) != 1 {
		t.Fatalf("own nodes = %v", body)
	}
	code, body = mpCall(t, viewerB, http.MethodGet, "/api/marketplace/nodes", "")
	if nodes, _ := body["nodes"].([]interface{}); code != http.StatusOK || len(nodes) != 0 {
		t.Fatalf("other org's nodes = %d %v, want none", code, body)
	}

	// Offers.
	offerJSON := `{"node_id":"fab-x","title":"Acme box","description":"fast","tags":["gpu","eu"],"usd_per_vcpu_hour":0.03,"usd_per_gb_egress":0.01,"max_vcpus":4,"max_memory_mb":4096,"max_disk_gb":40}`
	code, body = mpCall(t, opA, http.MethodPost, "/api/marketplace/offers", strings.Replace(offerJSON, "fab-x", "fab-y", 1))
	mustCode(t, "offer on an unassigned node", code, http.StatusForbidden, body)
	code, body = mpCall(t, opA, http.MethodPost, "/api/marketplace/offers", offerJSON)
	mustCode(t, "create offer", code, http.StatusCreated, body)
	offerID, _ := body["id"].(string)
	if body["status"] != "draft" || body["operator_name"] != "Acme Two" || body["node"] == nil {
		t.Fatalf("created offer = %v", body)
	}
	code, body = mpCall(t, opA, http.MethodPut, "/api/marketplace/offers/"+offerID, strings.Replace(offerJSON, "0.03", "0.04", 1))
	mustCode(t, "update offer", code, http.StatusOK, body)
	if body["usd_per_vcpu_hour"] != 0.04 {
		t.Fatalf("updated price = %v", body["usd_per_vcpu_hour"])
	}

	setStatus := func(h http.Handler, status string, want int) {
		t.Helper()
		code, body := mpCall(t, h, http.MethodPost, "/api/marketplace/offers/"+offerID+"/status", `{"status":"`+status+`"}`)
		mustCode(t, "status "+status, code, want, body)
	}
	browse := func() int {
		t.Helper()
		code, body := mpCall(t, viewerB, http.MethodGet, "/api/marketplace/offers?tag=gpu", "")
		mustCode(t, "browse", code, http.StatusOK, body)
		offers, _ := body["offers"].([]interface{})
		return len(offers)
	}
	if browse() != 0 {
		t.Fatal("a draft offer is listed")
	}
	setStatus(opA, "active", http.StatusOK)
	if browse() != 1 {
		t.Fatal("an active offer is not listed")
	}
	code, body = mpCall(t, viewerB, http.MethodGet, "/api/marketplace/offers/"+offerID, "")
	mustCode(t, "offer detail", code, http.StatusOK, body)
	if reviews, ok := body["reviews"].([]interface{}); !ok || len(reviews) != 0 {
		t.Fatalf("detail reviews = %v, want []", body["reviews"])
	}
	setStatus(admin, "active", http.StatusForbidden)
	setStatus(admin, "paused", http.StatusOK) // admin moderation
	if browse() != 0 {
		t.Fatal("a paused offer is listed")
	}
	code, body = mpCall(t, viewerB, http.MethodGet, "/api/marketplace/offers/"+offerID, "")
	mustCode(t, "paused offer for another org", code, http.StatusNotFound, body)
	code, body = mpCall(t, opA, http.MethodGet, "/api/marketplace/offers?mine=1", "")
	if offers, _ := body["offers"].([]interface{}); code != http.StatusOK || len(offers) != 1 {
		t.Fatalf("mine = %d %v, want the paused offer", code, body)
	}
	setStatus(opA, "active", http.StatusOK)

	// A suspended operator's offers leave the browse list.
	code, body = mpCall(t, admin, http.MethodPut, "/api/marketplace/operators/"+mpOrgA+"/status", `{"status":"suspended"}`)
	mustCode(t, "suspend", code, http.StatusOK, body)
	if browse() != 0 {
		t.Fatal("a suspended operator's offer is listed")
	}
	code, body = mpCall(t, opA, http.MethodPost, "/api/marketplace/offers", offerJSON)
	mustCode(t, "offer while suspended", code, http.StatusForbidden, body)
	code, body = mpCall(t, admin, http.MethodPut, "/api/marketplace/operators/"+mpOrgA+"/status", `{"status":"active"}`)
	mustCode(t, "reinstate", code, http.StatusOK, body)

	// The node cannot be released while a non-retired offer uses it.
	code, body = mpCall(t, admin, http.MethodPut, "/api/marketplace/nodes/fab-x", `{"operator_organization_id":""}`)
	mustCode(t, "release with live offer", code, http.StatusConflict, body)
	setStatus(opA, "retired", http.StatusOK)
	setStatus(opA, "active", http.StatusConflict)
	code, body = mpCall(t, admin, http.MethodPut, "/api/marketplace/nodes/fab-x", `{"operator_organization_id":""}`)
	mustCode(t, "release", code, http.StatusOK, body)
	var n int
	if err := db.QueryRow(`SELECT COUNT(*) FROM marketplace_nodes`).Scan(&n); err != nil || n != 0 {
		t.Fatalf("nodes after release = %d (%v), want 0", n, err)
	}
}

func TestMarketplaceDBOrderLifecycle(t *testing.T) {
	db := seedMarketplaceDB(t)
	t.Setenv("NOVACRON_MARKETPLACE_TAKE_RATE", "0.2")
	offerID := seedListedOffer(t, db, "")
	fakeFabric(t, fabricNode("fab-b", 8192, 0, 50, true))
	vmID := uuid.NewString()
	var spec clusterCreateSpec
	fakeOrderVM(t, vmID, nil, &spec)
	fakeOrderVMStatus(t, remoteVMStatus{State: "running"}, nil)
	buyer := newMarketplaceRouter(t, db, "operator", mpUserA)
	seller := newMarketplaceRouter(t, db, "operator", mpUserB)

	body := `{"offer_id":"` + offerID + `","name":"web-1","vcpus":2,"memory_mb":1024,"disk_size_gb":5,"image":"cirros"}`
	code, order := mpCall(t, buyer, http.MethodPost, "/api/marketplace/orders", body)
	mustCode(t, "order", code, http.StatusCreated, order)
	orderID, _ := order["id"].(string)
	if order["status"] != "active" || order["vm_id"] != vmID || order["usd_per_vcpu_hour"] != 1.0 ||
		order["take_rate"] != 0.2 || order["offer_title"] != "Beta box" || order["node_id"] != "fab-b" ||
		order["started_at"] == nil || order["vm_state"] != "running" || order["reviewed"] != false {
		t.Fatalf("order = %v", order)
	}
	var buyerUser string
	if err := db.QueryRow(`SELECT buyer_user_id::text FROM marketplace_orders WHERE id = $1`, orderID).Scan(&buyerUser); err != nil || buyerUser != mpUserA {
		t.Fatalf("buyer_user_id = %q (%v)", buyerUser, err)
	}

	// The snapshot survives a price change.
	if _, err := db.Exec(`UPDATE marketplace_offers SET usd_per_vcpu_hour = 9 WHERE id = $1`, offerID); err != nil {
		t.Fatalf("reprice: %v", err)
	}
	code, got := mpCall(t, buyer, http.MethodGet, "/api/marketplace/orders/"+orderID, "")
	mustCode(t, "get order", code, http.StatusOK, got)
	if got["usd_per_vcpu_hour"] != 1.0 {
		t.Fatalf("snapshot price = %v, want 1", got["usd_per_vcpu_hour"])
	}

	list := func(h http.Handler, role string) int {
		t.Helper()
		code, body := mpCall(t, h, http.MethodGet, "/api/marketplace/orders?role="+role, "")
		mustCode(t, "list "+role, code, http.StatusOK, body)
		orders, _ := body["orders"].([]interface{})
		return len(orders)
	}
	if list(buyer, "buyer") != 1 || list(seller, "operator") != 1 || list(buyer, "operator") != 0 || list(seller, "buyer") != 0 {
		t.Fatal("order lists are not scoped by role")
	}

	code, got = mpCall(t, buyer, http.MethodPost, "/api/marketplace/orders/"+orderID+"/review", `{"rating":5}`)
	mustCode(t, "review while running", code, http.StatusConflict, got)

	var actions []string
	fakeOrderVMControl(t, nil, &actions)
	code, got = mpCall(t, buyer, http.MethodPost, "/api/marketplace/orders/"+orderID+"/cancel", "")
	mustCode(t, "cancel", code, http.StatusOK, got)
	if got["status"] != "cancelled" || got["ended_at"] == nil || len(actions) != 1 || actions[0] != "delete:fab-b:"+vmID {
		t.Fatalf("cancel = %v actions %v", got, actions)
	}
	code, got = mpCall(t, buyer, http.MethodPost, "/api/marketplace/orders/"+orderID+"/cancel", "")
	mustCode(t, "second cancel", code, http.StatusConflict, got)

	code, got = mpCall(t, buyer, http.MethodPost, "/api/marketplace/orders/"+orderID+"/review", `{"rating":4,"comment":"solid"}`)
	mustCode(t, "review", code, http.StatusCreated, got)
	code, got = mpCall(t, buyer, http.MethodPost, "/api/marketplace/orders/"+orderID+"/review", `{"rating":1}`)
	mustCode(t, "repeat review", code, http.StatusConflict, got)
	code, got = mpCall(t, buyer, http.MethodGet, "/api/marketplace/offers/"+offerID, "")
	mustCode(t, "offer detail", code, http.StatusOK, got)
	if got["rating_count"] != 1.0 || got["rating_avg"] != 4.0 || len(got["reviews"].([]interface{})) != 1 {
		t.Fatalf("offer rating = %v", got)
	}

	// A guest its node no longer knows ends the order as completed.
	vm2 := uuid.NewString()
	fakeOrderVM(t, vm2, nil, nil)
	code, order2 := mpCall(t, buyer, http.MethodPost, "/api/marketplace/orders", body)
	mustCode(t, "second order", code, http.StatusCreated, order2)
	fakeOrderVMStatus(t, remoteVMStatus{State: "unknown", Error: "vm not found on this node"}, nil)
	code, got = mpCall(t, buyer, http.MethodGet, "/api/marketplace/orders/"+order2["id"].(string), "")
	if code != http.StatusOK || got["status"] != "completed" || got["ended_at"] == nil {
		t.Fatalf("refresh = %d %v, want completed", code, got)
	}

	// A failed create is recorded on the order.
	fakeOrderVM(t, "", context.DeadlineExceeded, nil)
	code, got = mpCall(t, buyer, http.MethodPost, "/api/marketplace/orders", body)
	mustCode(t, "failed order", code, http.StatusBadGateway, got)
	var failed int
	if err := db.QueryRow(`SELECT COUNT(*) FROM marketplace_orders WHERE status = 'failed' AND error <> '' AND vm_id IS NULL`).Scan(&failed); err != nil || failed != 1 {
		t.Fatalf("failed orders = %d (%v), want 1", failed, err)
	}
}

func TestMarketplaceDBResolveImportedOrg(t *testing.T) {
	db := seedMarketplaceDB(t)
	offerID := seedListedOffer(t, db, "")
	vmID := uuid.NewString()
	if _, err := db.Exec(`
		INSERT INTO marketplace_orders (offer_id, buyer_organization_id, vm_id, name, vcpus, memory_mb, disk_gb,
			usd_per_vcpu_hour, usd_per_gb_egress, usd_per_migration, take_rate, status)
		VALUES ($1, $2, $3, 'g', 1, 256, 1, 1, 0, 0, 0.12, 'active')`, offerID, mpOrgA, vmID); err != nil {
		t.Fatalf("seed order: %v", err)
	}
	ctx := context.Background()
	// The peer stamped its own default org; the order's buyer wins.
	if got := resolveImportedOrg(ctx, db, collectedUsageEvent{VMID: vmID, OrganizationID: defaultOrganizationID}); got != mpOrgA {
		t.Fatalf("order VM org = %s, want the buyer %s", got, mpOrgA)
	}
	if got := resolveImportedOrg(ctx, db, collectedUsageEvent{VMID: uuid.NewString(), OrganizationID: mpOrgB}); got != mpOrgB {
		t.Fatalf("non-order VM org = %s, want the event's own %s", got, mpOrgB)
	}
	if got := resolveImportedOrg(ctx, db, collectedUsageEvent{VMID: "not-a-uuid", OrganizationID: uuid.NewString()}); got != defaultOrganizationID {
		t.Fatalf("unknown org = %s, want the default", got)
	}
}

func TestMarketplaceDBPayoutsEarningsStats(t *testing.T) {
	db := seedMarketplaceDB(t)
	t.Setenv("STRIPE_SECRET_KEY", "")
	ctx := context.Background()
	offerID := seedListedOffer(t, db, "")
	vmID := uuid.NewString()
	var orderID string
	if err := db.QueryRow(`
		INSERT INTO marketplace_orders (offer_id, buyer_organization_id, vm_id, name, vcpus, memory_mb, disk_gb,
			usd_per_vcpu_hour, usd_per_gb_egress, usd_per_migration, take_rate, status, started_at)
		VALUES ($1, $2, $3, 'g', 1, 256, 1, 1, 0, 0, 0.12, 'active', NOW()) RETURNING id::text`, offerID, mpOrgA, vmID).Scan(&orderID); err != nil {
		t.Fatalf("seed order: %v", err)
	}
	now := time.Now().UTC()
	start := time.Date(now.Year(), now.Month(), 1, 0, 0, 0, 0, time.UTC)
	end := start.AddDate(0, 1, 0)
	recordUsageEvent(ctx, db, usageEvent{OrganizationID: mpOrgA, EventType: "vcpu_seconds", VMID: vmID,
		Quantity: 36000, Unit: "vcpu_seconds", OccurredAt: now}) // 10 vCPU hours at $1

	invoiceID, created, err := generateInvoice(ctx, db, mpOrgA, start, end, usageRates{PerVCPUHour: 0.5})
	if err != nil || !created {
		t.Fatalf("generate invoice: %v %v", created, err)
	}
	lines := invoiceLinesFor(ctx, db, invoiceID)
	if len(lines) != 1 || lines[0].Kind != "marketplace" || lines[0].AmountCents != 1000 || lines[0].FeeCents != 120 ||
		lines[0].OrderID != orderID || lines[0].OfferID != offerID || lines[0].OperatorOrg != mpOrgB {
		t.Fatalf("invoice lines = %+v, want one marketplace line of 1000 with fee 120", lines)
	}

	seller := newMarketplaceRouter(t, db, "operator", mpUserB)
	admin := newMarketplaceRouter(t, db, "admin", mpUserA)
	earnings := func() map[string]interface{} {
		t.Helper()
		code, body := mpCall(t, seller, http.MethodGet, "/api/marketplace/earnings", "")
		mustCode(t, "earnings", code, http.StatusOK, body)
		return body
	}
	if e := earnings(); e["pending_cents"] != 880.0 || e["accrued_cents"] != 0.0 || e["paid_cents"] != 0.0 {
		t.Fatalf("earnings on an open invoice = %v", e)
	}

	generate := func() []interface{} {
		t.Helper()
		code, body := mpCall(t, admin, http.MethodPost, "/api/marketplace/payouts/generate", "")
		mustCode(t, "generate payouts", code, http.StatusOK, body)
		p, _ := body["payouts"].([]interface{})
		return p
	}
	if p := generate(); len(p) != 0 {
		t.Fatalf("payouts before the invoice is paid = %v", p)
	}
	if _, err := db.Exec(`UPDATE invoices SET status = 'paid', paid_at = NOW() WHERE id = $1`, invoiceID); err != nil {
		t.Fatalf("pay invoice: %v", err)
	}
	if e := earnings(); e["pending_cents"] != 0.0 || e["accrued_cents"] != 880.0 {
		t.Fatalf("earnings on a paid invoice = %v", e)
	}
	payouts := generate()
	if len(payouts) != 1 {
		t.Fatalf("payouts = %v, want one", payouts)
	}
	p := payouts[0].(map[string]interface{})
	if p["gross_cents"] != 1000.0 || p["fee_cents"] != 120.0 || p["net_cents"] != 880.0 || p["status"] != "accrued" ||
		p["operator_name"] != "Beta Compute" || p["paid_at"] != nil {
		t.Fatalf("payout = %v", p)
	}
	payoutID := p["id"].(string)
	var stamped int
	if err := db.QueryRow(`SELECT COUNT(*) FROM invoice_lines WHERE payout_id = $1`, payoutID).Scan(&stamped); err != nil || stamped != 1 {
		t.Fatalf("stamped lines = %d (%v), want 1", stamped, err)
	}
	if again := generate(); len(again) != 0 {
		t.Fatalf("second generate = %v, want nothing new", again)
	}
	if e := earnings(); e["accrued_cents"] != 880.0 {
		t.Fatalf("earnings with an accrued payout = %v", e)
	}

	code, body := mpCall(t, seller, http.MethodGet, "/api/marketplace/payouts", "")
	if list, _ := body["payouts"].([]interface{}); code != http.StatusOK || len(list) != 1 || body["has_more"] != false || body["limit"] != float64(marketplaceDefaultLimit) {
		t.Fatalf("operator payouts = %d %v", code, body)
	}
	code, body = mpCall(t, admin, http.MethodGet, "/api/marketplace/payouts?limit=1&offset=1", "")
	if list, _ := body["payouts"].([]interface{}); code != http.StatusOK || len(list) != 0 || body["has_more"] != false {
		t.Fatalf("admin payouts past the only one = %d %v", code, body)
	}
	code, body = mpCall(t, newMarketplaceRouter(t, db, "operator", mpUserA), http.MethodGet, "/api/marketplace/payouts", "")
	if list, _ := body["payouts"].([]interface{}); code != http.StatusOK || len(list) != 0 {
		t.Fatalf("another operator's payouts = %d %v, want none", code, body)
	}

	code, body = mpCall(t, admin, http.MethodPost, "/api/marketplace/payouts/"+payoutID+"/pay", `{}`)
	mustCode(t, "pay without reference", code, http.StatusBadRequest, body)
	code, body = mpCall(t, admin, http.MethodPost, "/api/marketplace/payouts/"+payoutID+"/pay", `{"reference":"wire-77"}`)
	mustCode(t, "pay", code, http.StatusOK, body)
	if body["status"] != "paid" || body["payment_provider"] != "manual" || body["payment_reference"] != "wire-77" || body["paid_at"] == nil {
		t.Fatalf("paid payout = %v", body)
	}
	code, body = mpCall(t, admin, http.MethodPost, "/api/marketplace/payouts/"+payoutID+"/pay", `{"reference":"wire-78"}`)
	mustCode(t, "second pay", code, http.StatusConflict, body)

	e := earnings()
	if e["paid_cents"] != 880.0 || e["accrued_cents"] != 0.0 {
		t.Fatalf("earnings after pay = %v", e)
	}
	byOffer := e["by_offer"].([]interface{})
	if len(byOffer) != 1 {
		t.Fatalf("by_offer = %v", byOffer)
	}
	if bo := byOffer[0].(map[string]interface{}); bo["offer_id"] != offerID || bo["gross_cents"] != 1000.0 || bo["net_cents"] != 880.0 || bo["orders"] != 1.0 {
		t.Fatalf("by_offer = %v", bo)
	}
	monthly := e["monthly"].([]interface{})
	last := monthly[len(monthly)-1].(map[string]interface{})
	if len(monthly) != 12 || last["month"] != start.Format("2006-01") || last["gross_cents"] != 1000.0 || last["net_cents"] != 880.0 {
		t.Fatalf("monthly = %v", monthly)
	}

	code, body = mpCall(t, admin, http.MethodGet, "/api/marketplace/admin/stats", "")
	mustCode(t, "stats", code, http.StatusOK, body)
	orders := body["orders"].(map[string]interface{})
	if body["gmv_cents"] != 1000.0 || body["fee_cents"] != 120.0 || body["operators"] != 1.0 || body["active_offers"] != 1.0 ||
		orders["active"] != 1.0 || orders["failed"] != 0.0 {
		t.Fatalf("stats = %v", body)
	}
}

// TestMarketplaceDBVMDeleteRemovesRow: the peer-side delete RPC removes the
// guest and this node's vms row; a delete the manager refuses keeps the row.
func TestMarketplaceDBVMDeleteRemovesRow(t *testing.T) {
	db := openTestDB(t)
	t.Setenv("NOVACRON_NODE_ID", "itest-node")
	t.Setenv("NOVACRON_MIGRATION_SECRET", "s3cret")
	m := newStubVMManager(t)
	ctx := context.Background()
	vmID, _, err := createVMLocal(ctx, db, m, clusterCreateSpec{Name: "del-me", VCPUs: 1, MemoryMB: 256, DiskSizeGB: 1})
	if err != nil {
		t.Fatalf("create: %v", err)
	}
	stray := uuid.NewString()
	if _, err := db.Exec(`INSERT INTO vms (id, name, state, cpu_cores, memory_mb, disk_gb, node_id) VALUES ($1, 'stray', 'stopped', 1, 256, 1, 'itest-node')`, stray); err != nil {
		t.Fatalf("seed stray row: %v", err)
	}
	router := mux.NewRouter()
	registerFabricNodeRPCs(router, db, m, t.TempDir())
	srv := httptest.NewServer(router)
	defer srv.Close()

	del := func(id string) int {
		t.Helper()
		payload, _ := json.Marshal(map[string]string{"vm_id": id})
		req, _ := http.NewRequest(http.MethodPost, srv.URL+"/internal/fabric/vm-delete", strings.NewReader(string(payload)))
		req.Header.Set("X-Migration-Secret", "s3cret")
		resp, err := http.DefaultClient.Do(req)
		if err != nil {
			t.Fatalf("vm-delete: %v", err)
		}
		resp.Body.Close()
		return resp.StatusCode
	}
	rows := func(id string) int {
		t.Helper()
		var n int
		if err := db.QueryRow(`SELECT COUNT(*) FROM vms WHERE id = $1`, id).Scan(&n); err != nil {
			t.Fatalf("count: %v", err)
		}
		return n
	}
	if code := del(vmID); code != http.StatusOK || rows(vmID) != 0 {
		t.Fatalf("vm-delete = %d, rows left %d; want 200 and the row gone", code, rows(vmID))
	}
	if code := del(stray); code != http.StatusInternalServerError || rows(stray) != 1 {
		t.Fatalf("refused vm-delete = %d, rows left %d; want 500 and the row kept", code, rows(stray))
	}
}

// TestMarketplaceDBListPaging: the operator and order lists page with
// limit/offset on a real database (LIMIT/OFFSET parameters, stable order) and
// report has_more; an out-of-range limit is a 400.
func TestMarketplaceDBListPaging(t *testing.T) {
	db := seedMarketplaceDB(t)
	offerID := seedListedOffer(t, db, "")
	if _, err := db.Exec(`INSERT INTO marketplace_operators (organization_id, display_name) VALUES ($1, 'Alpha Compute')`, mpOrgA); err != nil {
		t.Fatalf("seed operator A: %v", err)
	}
	for i := 0; i < 3; i++ {
		if _, err := db.Exec(`
			INSERT INTO marketplace_orders (offer_id, buyer_organization_id, name, vcpus, memory_mb, disk_gb,
				usd_per_vcpu_hour, usd_per_gb_egress, usd_per_migration, take_rate, status, created_at)
			VALUES ($1, $2, $3, 1, 256, 1, 1, 0, 0, 0.12, 'completed', NOW() - make_interval(mins => $4))`,
			offerID, mpOrgA, fmt.Sprintf("order-%d", i), i); err != nil {
			t.Fatalf("seed order: %v", err)
		}
	}
	admin := newMarketplaceRouter(t, db, "admin", mpUserA)
	buyer := newMarketplaceRouter(t, db, "operator", mpUserA)

	code, page := mpCall(t, admin, http.MethodGet, "/api/marketplace/operators?limit=1", "")
	ops, _ := page["operators"].([]interface{})
	if code != http.StatusOK || len(ops) != 1 || page["has_more"] != true || page["limit"] != float64(1) {
		t.Fatalf("operators page 1 = %d %v", code, page)
	}
	code, page = mpCall(t, admin, http.MethodGet, "/api/marketplace/operators?limit=1&offset=1", "")
	ops2, _ := page["operators"].([]interface{})
	if code != http.StatusOK || len(ops2) != 1 || page["has_more"] != false ||
		ops2[0].(map[string]interface{})["organization_id"] == ops[0].(map[string]interface{})["organization_id"] {
		t.Fatalf("operators page 2 = %d %v", code, page)
	}

	seen := map[string]bool{}
	for offset := 0; offset < 3; offset += 2 {
		code, page = mpCall(t, buyer, http.MethodGet, fmt.Sprintf("/api/marketplace/orders?limit=2&offset=%d", offset), "")
		orders, _ := page["orders"].([]interface{})
		if code != http.StatusOK {
			t.Fatalf("orders offset %d = %d %v", offset, code, page)
		}
		for _, o := range orders {
			seen[o.(map[string]interface{})["name"].(string)] = true
		}
		if want := offset == 0; page["has_more"] != want {
			t.Fatalf("orders offset %d has_more = %v", offset, page["has_more"])
		}
	}
	if len(seen) != 3 {
		t.Fatalf("paging returned %d distinct orders, want 3: %v", len(seen), seen)
	}
	code, page = mpCall(t, admin, http.MethodGet, "/api/marketplace/orders?role=all", "")
	if all, _ := page["orders"].([]interface{}); code != http.StatusOK || len(all) != 3 {
		t.Fatalf("admin orders = %d %v, want all 3", code, page)
	}
	if code, _ := mpCall(t, buyer, http.MethodGet, "/api/marketplace/orders?limit=501", ""); code != http.StatusBadRequest {
		t.Fatalf("limit=501 = %d, want 400", code)
	}
	if code, _ := mpCall(t, buyer, http.MethodGet, "/api/marketplace/offers?limit=0", ""); code != http.StatusBadRequest {
		t.Fatalf("offers limit=0 = %d, want 400", code)
	}
}
