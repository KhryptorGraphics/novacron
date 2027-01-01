package main

import (
	"context"
	"database/sql"
	"encoding/json"
	"errors"
	"net/http"
	"testing"
	"time"

	"github.com/DATA-DOG/go-sqlmock"
	core_vm "github.com/khryptorgraphics/novacron/backend/core/vm"
)

const mpVM = "00000000-0000-0000-0000-0000000000d1"

// fakeOrderVM replaces the guest create path; the spec it was handed is
// written to *got.
func fakeOrderVM(t *testing.T, vmID string, err error, got *clusterCreateSpec) {
	t.Helper()
	prev := createOrderVM
	createOrderVM = func(_ context.Context, _ *sql.DB, _ *core_vm.VMManager, _ NodeCapacity, spec clusterCreateSpec) (string, error) {
		if got != nil {
			*got = spec
		}
		return vmID, err
	}
	t.Cleanup(func() { createOrderVM = prev })
}

// fakeOrderVMStatus replaces the guest status probe.
func fakeOrderVMStatus(t *testing.T, st remoteVMStatus, err error) {
	t.Helper()
	prev := orderVMStatus
	orderVMStatus = func(context.Context, *core_vm.VMManager, string, string) (remoteVMStatus, error) { return st, err }
	t.Cleanup(func() { orderVMStatus = prev })
}

// fakeOrderVMControl replaces stop/start/delete; actions are appended to *got.
func fakeOrderVMControl(t *testing.T, err error, got *[]string) {
	t.Helper()
	prev := orderVMControl
	orderVMControl = func(_ context.Context, _ *sql.DB, _ *core_vm.VMManager, nodeID, vmID, action string) error {
		if got != nil {
			*got = append(*got, action+":"+nodeID+":"+vmID)
		}
		return err
	}
	t.Cleanup(func() { orderVMControl = prev })
}

func orderRowColumns() []string {
	return []string{"id", "offer_id", "title", "node_id", "op_org", "buyer", "name", "vcpus", "memory_mb",
		"disk_gb", "image", "vm_id", "p1", "p2", "p3", "take_rate", "status", "error", "reviewed",
		"created_at", "started_at", "ended_at"}
}

func orderRow(buyer, operatorOrg, status string, started *time.Time, reviewed bool) *sqlmock.Rows {
	var startedAt interface{}
	if started != nil {
		startedAt = *started
	}
	return sqlmock.NewRows(orderRowColumns()).AddRow(mpOrder, mpOffer, "Fast box", "node-1", operatorOrg, buyer,
		"web-1", 1, 512, 5, "cirros", mpVM, 0.027, 0.01, 0.0, 0.12, status, "", reviewed,
		time.Now(), startedAt, nil)
}

const orderBody = `{"offer_id":"` + mpOffer + `","name":"web-1","vcpus":2,"memory_mb":2048,"disk_size_gb":10,"image":"cirros"}`

// expectListedOffer queues the caller and an offer lookup for POST /orders.
func expectListedOffer(mock sqlmock.Sqlmock, offerStatus, operatorStatus string) {
	expectCaller(mock, mpUserA, mpOrgA)
	mock.ExpectQuery("FROM marketplace_offers f").WithArgs(mpOffer).
		WillReturnRows(offerRow(sqlmock.NewRows(offerRowColumns()), mpOffer, mpOrgB, operatorStatus, "node-1", offerStatus))
}

func TestMarketplaceOrderCreateRefusals(t *testing.T) {
	fakeOrderVM(t, "", errors.New("must not be called"), nil)
	cases := []struct {
		name     string
		offer    string
		operator string
		body     string
		fabric   []nodeProfile
		want     int
	}{
		{"paused offer", "paused", "active", orderBody, []nodeProfile{fabricNode("node-1", 8192, 0, 50, true)}, http.StatusNotFound},
		{"suspended operator", "active", "suspended", orderBody, []nodeProfile{fabricNode("node-1", 8192, 0, 50, true)}, http.StatusNotFound},
		{"over the offer maxima", "active", "active",
			`{"offer_id":"` + mpOffer + `","name":"web-1","vcpus":5,"memory_mb":2048,"disk_size_gb":10}`,
			[]nodeProfile{fabricNode("node-1", 8192, 0, 50, true)}, http.StatusBadRequest},
		{"node unreachable", "active", "active", orderBody, []nodeProfile{fabricNode("node-1", 8192, 0, 50, false)}, http.StatusServiceUnavailable},
		{"node missing", "active", "active", orderBody, nil, http.StatusServiceUnavailable},
		{"no memory", "active", "active", orderBody, []nodeProfile{fabricNode("node-1", 8192, 7000, 50, true)}, http.StatusConflict},
		{"no disk", "active", "active", orderBody, []nodeProfile{fabricNode("node-1", 8192, 0, 5, true)}, http.StatusConflict},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			db, mock, _ := sqlmock.New()
			defer db.Close()
			fakeFabric(t, c.fabric...)
			expectListedOffer(mock, c.offer, c.operator)
			code, body := mpCall(t, newMarketplaceRouter(t, db, "operator", mpUserA), http.MethodPost, "/api/marketplace/orders", c.body)
			if code != c.want {
				t.Fatalf("status = %d %v, want %d", code, body, c.want)
			}
			if err := mock.ExpectationsWereMet(); err != nil {
				t.Fatalf("expectations: %v", err)
			}
		})
	}
}

func TestMarketplaceOrderCreateSuccess(t *testing.T) {
	db, mock, err := sqlmock.New()
	if err != nil {
		t.Fatalf("sqlmock: %v", err)
	}
	defer db.Close()
	t.Setenv("NOVACRON_MARKETPLACE_TAKE_RATE", "")
	fakeFabric(t, fabricNode("node-1", 8192, 1024, 50, true))
	var spec clusterCreateSpec
	fakeOrderVM(t, mpVM, nil, &spec)
	fakeOrderVMStatus(t, remoteVMStatus{State: "running"}, nil)

	expectListedOffer(mock, "active", "active")
	mock.ExpectQuery("INSERT INTO marketplace_orders").
		WithArgs(mpOffer, mpOrgA, mpUserA, "web-1", 2, 2048, 10, "cirros", 0.12).
		WillReturnRows(sqlmock.NewRows([]string{"id"}).AddRow(mpOrder))
	mock.ExpectExec("UPDATE marketplace_orders SET vm_id").
		WithArgs(mpOrder, mpVM).WillReturnResult(sqlmock.NewResult(0, 1))
	started := time.Now()
	mock.ExpectQuery("FROM marketplace_orders o").WithArgs(mpOrder).
		WillReturnRows(orderRow(mpOrgA, mpOrgB, "active", &started, false))

	code, body := mpCall(t, newMarketplaceRouter(t, db, "operator", mpUserA), http.MethodPost, "/api/marketplace/orders", orderBody)
	if code != http.StatusCreated || body["status"] != "active" || body["vm_id"] != mpVM || body["vm_state"] != "running" {
		t.Fatalf("create = %d %v, want 201 active with the vm", code, body)
	}
	if spec.Command != "" || spec.OrganizationID != mpOrgA || spec.Tags["marketplace_order_id"] != mpOrder ||
		spec.VCPUs != 2 || spec.MemoryMB != 2048 || spec.DiskSizeGB != 10 || spec.Image != "cirros" {
		t.Fatalf("create spec = %+v, want a KVM guest for the buyer tagged with the order", spec)
	}
	if err := mock.ExpectationsWereMet(); err != nil {
		t.Fatalf("expectations: %v", err)
	}
}

func TestMarketplaceOrderCreateFailedGuest(t *testing.T) {
	db, mock, err := sqlmock.New()
	if err != nil {
		t.Fatalf("sqlmock: %v", err)
	}
	defer db.Close()
	fakeFabric(t, fabricNode("node-1", 8192, 0, 50, true))
	fakeOrderVM(t, "", errors.New("qemu exploded"), nil)

	expectListedOffer(mock, "active", "active")
	mock.ExpectQuery("INSERT INTO marketplace_orders").WillReturnRows(sqlmock.NewRows([]string{"id"}).AddRow(mpOrder))
	mock.ExpectExec("UPDATE marketplace_orders SET status = 'failed'").
		WithArgs(mpOrder, "qemu exploded").WillReturnResult(sqlmock.NewResult(0, 1))

	code, body := mpCall(t, newMarketplaceRouter(t, db, "operator", mpUserA), http.MethodPost, "/api/marketplace/orders", orderBody)
	if code != http.StatusBadGateway {
		t.Fatalf("failed guest = %d %v, want 502", code, body)
	}
	if err := mock.ExpectationsWereMet(); err != nil {
		t.Fatalf("expectations: %v", err)
	}
}

func TestMarketplaceOrderOtherOrgIsNotFound(t *testing.T) {
	db, mock, err := sqlmock.New()
	if err != nil {
		t.Fatalf("sqlmock: %v", err)
	}
	defer db.Close()
	mock.ExpectQuery("FROM marketplace_orders o").WithArgs(mpOrder).
		WillReturnRows(orderRow(mpOrgB, mpOrgB, "active", nil, false))
	expectCaller(mock, mpUserA, mpOrgA)
	if code, _ := mpCall(t, newMarketplaceRouter(t, db, "operator", mpUserA), http.MethodGet, "/api/marketplace/orders/"+mpOrder, ""); code != http.StatusNotFound {
		t.Fatalf("another org's order = %d, want 404", code)
	}
}

func TestMarketplaceOrderControlRules(t *testing.T) {
	started := time.Now().Add(-time.Hour)
	t.Run("cancel of an ended order", func(t *testing.T) {
		db, mock, _ := sqlmock.New()
		defer db.Close()
		fakeOrderVMControl(t, errors.New("must not be called"), nil)
		mock.ExpectQuery("FROM marketplace_orders o").WithArgs(mpOrder).
			WillReturnRows(orderRow(mpOrgA, mpOrgB, "completed", &started, false))
		expectCaller(mock, mpUserA, mpOrgA)
		if code, _ := mpCall(t, newMarketplaceRouter(t, db, "operator", mpUserA), http.MethodPost, "/api/marketplace/orders/"+mpOrder+"/cancel", ""); code != http.StatusConflict {
			t.Fatalf("cancel of a completed order = %d, want 409", code)
		}
	})
	t.Run("the offer's operator may not stop the buyer's guest", func(t *testing.T) {
		db, mock, _ := sqlmock.New()
		defer db.Close()
		fakeOrderVMControl(t, errors.New("must not be called"), nil)
		mock.ExpectQuery("FROM marketplace_orders o").WithArgs(mpOrder).
			WillReturnRows(orderRow(mpOrgB, mpOrgA, "active", &started, false))
		expectCaller(mock, mpUserA, mpOrgA)
		if code, _ := mpCall(t, newMarketplaceRouter(t, db, "operator", mpUserA), http.MethodPost, "/api/marketplace/orders/"+mpOrder+"/stop", ""); code != http.StatusForbidden {
			t.Fatalf("operator stopping a buyer's guest = %d, want 403", code)
		}
	})
	t.Run("buyer stops the guest on its node", func(t *testing.T) {
		db, mock, _ := sqlmock.New()
		defer db.Close()
		var actions []string
		fakeOrderVMControl(t, nil, &actions)
		fakeOrderVMStatus(t, remoteVMStatus{State: "stopped"}, nil)
		mock.ExpectQuery("FROM marketplace_orders o").WithArgs(mpOrder).
			WillReturnRows(orderRow(mpOrgA, mpOrgB, "active", &started, false))
		expectCaller(mock, mpUserA, mpOrgA)
		code, body := mpCall(t, newMarketplaceRouter(t, db, "operator", mpUserA), http.MethodPost, "/api/marketplace/orders/"+mpOrder+"/stop", "")
		if code != http.StatusOK || body["vm_state"] != "stopped" || len(actions) != 1 || actions[0] != "stop:node-1:"+mpVM {
			t.Fatalf("stop = %d %v actions %v", code, body, actions)
		}
	})
}

func TestMarketplaceOrderRefresh(t *testing.T) {
	started := time.Now().Add(-time.Hour)
	t.Run("guest gone completes the order", func(t *testing.T) {
		db, mock, _ := sqlmock.New()
		defer db.Close()
		fakeOrderVMStatus(t, remoteVMStatus{State: "unknown", Error: "vm not found on this node"}, nil)
		mock.ExpectQuery("FROM marketplace_orders o").WithArgs(mpOrder).
			WillReturnRows(orderRow(mpOrgA, mpOrgB, "active", &started, false))
		expectCaller(mock, mpUserA, mpOrgA)
		mock.ExpectQuery("UPDATE marketplace_orders SET status = 'completed'").WithArgs(mpOrder).
			WillReturnRows(sqlmock.NewRows([]string{"ended_at"}).AddRow(time.Now()))
		code, body := mpCall(t, newMarketplaceRouter(t, db, "viewer", mpUserA), http.MethodGet, "/api/marketplace/orders/"+mpOrder, "")
		if code != http.StatusOK || body["status"] != "completed" || body["ended_at"] == nil {
			t.Fatalf("refresh = %d %v, want completed with ended_at", code, body)
		}
	})
	t.Run("unreachable node leaves the order alone", func(t *testing.T) {
		db, mock, _ := sqlmock.New()
		defer db.Close()
		fakeOrderVMStatus(t, remoteVMStatus{}, errors.New("dial tcp: refused"))
		mock.ExpectQuery("FROM marketplace_orders o").WithArgs(mpOrder).
			WillReturnRows(orderRow(mpOrgA, mpOrgB, "active", &started, false))
		expectCaller(mock, mpUserA, mpOrgA)
		code, body := mpCall(t, newMarketplaceRouter(t, db, "viewer", mpUserA), http.MethodGet, "/api/marketplace/orders/"+mpOrder, "")
		if code != http.StatusOK || body["status"] != "active" || body["vm_state"] != "unreachable" {
			t.Fatalf("refresh = %d %v, want active and unreachable", code, body)
		}
		if err := mock.ExpectationsWereMet(); err != nil {
			t.Fatalf("an unreachable node changed the order: %v", err)
		}
	})
}

func TestMarketplaceReviewRules(t *testing.T) {
	started := time.Now().Add(-time.Hour)
	review := func(t *testing.T, db *sql.DB, body string) int {
		code, _ := mpCall(t, newMarketplaceRouter(t, db, "viewer", mpUserA), http.MethodPost, "/api/marketplace/orders/"+mpOrder+"/review", body)
		return code
	}
	t.Run("rating out of range", func(t *testing.T) {
		db, _, _ := sqlmock.New()
		defer db.Close()
		if code := review(t, db, `{"rating":6}`); code != http.StatusBadRequest {
			t.Fatalf("rating 6 = %d, want 400", code)
		}
	})
	t.Run("order still running", func(t *testing.T) {
		db, mock, _ := sqlmock.New()
		defer db.Close()
		mock.ExpectQuery("FROM marketplace_orders o").WithArgs(mpOrder).WillReturnRows(orderRow(mpOrgA, mpOrgB, "active", &started, false))
		expectCaller(mock, mpUserA, mpOrgA)
		if code := review(t, db, `{"rating":5}`); code != http.StatusConflict {
			t.Fatalf("review of an active order = %d, want 409", code)
		}
	})
	t.Run("order never started", func(t *testing.T) {
		db, mock, _ := sqlmock.New()
		defer db.Close()
		mock.ExpectQuery("FROM marketplace_orders o").WithArgs(mpOrder).WillReturnRows(orderRow(mpOrgA, mpOrgB, "cancelled", nil, false))
		expectCaller(mock, mpUserA, mpOrgA)
		if code := review(t, db, `{"rating":5}`); code != http.StatusConflict {
			t.Fatalf("review of a never-started order = %d, want 409", code)
		}
	})
	t.Run("operator side may not review", func(t *testing.T) {
		db, mock, _ := sqlmock.New()
		defer db.Close()
		mock.ExpectQuery("FROM marketplace_orders o").WithArgs(mpOrder).WillReturnRows(orderRow(mpOrgB, mpOrgA, "completed", &started, false))
		expectCaller(mock, mpUserA, mpOrgA)
		if code := review(t, db, `{"rating":5}`); code != http.StatusForbidden {
			t.Fatalf("operator review = %d, want 403", code)
		}
	})
	t.Run("second review", func(t *testing.T) {
		db, mock, _ := sqlmock.New()
		defer db.Close()
		mock.ExpectQuery("FROM marketplace_orders o").WithArgs(mpOrder).WillReturnRows(orderRow(mpOrgA, mpOrgB, "completed", &started, true))
		expectCaller(mock, mpUserA, mpOrgA)
		mock.ExpectQuery("INSERT INTO marketplace_reviews").
			WithArgs(mpOrder, mpOffer, mpOrgA, 4, "solid").
			WillReturnRows(sqlmock.NewRows([]string{"rating", "comment", "created_at"}))
		if code := review(t, db, `{"rating":4,"comment":" solid "}`); code != http.StatusConflict {
			t.Fatalf("repeat review = %d, want 409", code)
		}
	})
}

// TestMarketplaceOrderRefusesHostImagePaths: an order image that is not a
// file name is refused before the order row exists, and on the offer's own
// node a name with no file in the images directory is refused the same way;
// no guest is created either way.
func TestMarketplaceOrderRefusesHostImagePaths(t *testing.T) {
	for _, c := range []struct {
		name, image string
		node        nodeProfile
		offerRead   bool
	}{
		{"absolute path on a peer", "/var/lib/novacron/vms/victim/disk.qcow2", fabricNode("node-1", 8192, 0, 50, true), false},
		{"protocol string on a peer", `json:{"file.filename":"/etc/shadow"}`, fabricNode("node-1", 8192, 0, 50, true), false},
		{"traversal on a peer", "../vms/x/disk.qcow2", fabricNode("node-1", 8192, 0, 50, true), false},
		{"missing file on this node", "cirros.qcow2", nodeProfile{NodeCapacity: NodeCapacity{
			NodeID: "node-1", Arch: "amd64", Cores: 8, MemTotalMB: 8192, StorageTotalGB: 100, StorageFreeGB: 50, Reachable: true,
		}}, true},
	} {
		t.Run(c.name, func(t *testing.T) {
			// The offer's node is node-1: this node when the case is local.
			if c.offerRead {
				t.Setenv("NOVACRON_NODE_ID", "node-1")
			} else {
				t.Setenv("NOVACRON_NODE_ID", "node-self")
			}
			db, mock, err := sqlmock.New()
			if err != nil {
				t.Fatalf("sqlmock: %v", err)
			}
			defer db.Close()
			fakeFabric(t, c.node)
			created := false
			prev := createOrderVM
			createOrderVM = func(context.Context, *sql.DB, *core_vm.VMManager, NodeCapacity, clusterCreateSpec) (string, error) {
				created = true
				return "", nil
			}
			t.Cleanup(func() { createOrderVM = prev })
			if c.offerRead {
				expectListedOffer(mock, "active", "active")
				expectDrainState(mock, "node-1", "")
			} else {
				expectCaller(mock, mpUserA, mpOrgA)
			}
			body, _ := json.Marshal(map[string]interface{}{"offer_id": mpOffer, "name": "web-1", "vcpus": 1, "memory_mb": 256, "disk_size_gb": 1, "image": c.image})
			code, out := mpCall(t, newMarketplaceRouter(t, db, "operator", mpUserA), http.MethodPost, "/api/marketplace/orders", string(body))
			if code != http.StatusBadRequest || out["error"] != errInvalidImage.Error() {
				t.Fatalf("image %q: %d %v, want 400 image refusal", c.image, code, out)
			}
			if created {
				t.Fatal("a refused image reached the guest create")
			}
			if err := mock.ExpectationsWereMet(); err != nil {
				t.Fatalf("expectations (no order row may be written): %v", err)
			}
		})
	}
}
