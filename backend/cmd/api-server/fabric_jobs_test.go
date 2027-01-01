package main

import (
	"bytes"
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"regexp"
	"strings"
	"testing"
	"time"

	"github.com/DATA-DOG/go-sqlmock"
	"github.com/gorilla/mux"
)

// nodeProfile fixtures: RTT-only fallback rates with a fresh RTT sample.
func fastLink() *linkProfile { return &linkProfile{RTTMS: 0.4} }
func slowLink() *linkProfile { return &linkProfile{RTTMS: 40} }

// TestEstimatedMoveCostPrefersFastLink: same bytes cost less over the lower-RTT
// link, and zero bytes means only the run-time proxy remains.
func TestEstimatedMoveCostPrefersFastLink(t *testing.T) {
	fast := nodeProfile{NodeCapacity: NodeCapacity{NodeID: "fast"}, Link: fastLink()}
	slow := nodeProfile{NodeCapacity: NodeCapacity{NodeID: "slow"}, Link: slowLink()}
	spec := fabricJobSpec{BytesToMove: 1 << 30, MemoryMB: 512}

	cf, cs := estimatedMoveCostS(fast, spec), estimatedMoveCostS(slow, spec)
	if !(cf < cs) {
		t.Fatalf("fast-link cost %v should be below slow-link cost %v", cf, cs)
	}

	// With no bytes to move, cost is the run-time proxy only: equal across links.
	spec0 := fabricJobSpec{MemoryMB: 512}
	if estimatedMoveCostS(fast, spec0) != estimatedMoveCostS(slow, spec0) {
		t.Fatal("zero-byte jobs should have link-independent cost")
	}
}

// TestEstimatedMoveCostUsesBitsPerSecond: link rates are bits per second, so
// 125 MB at a measured 100 Mbit/s takes 10 s, plus 1 s of run proxy.
func TestEstimatedMoveCostUsesBitsPerSecond(t *testing.T) {
	t.Setenv("NOVACRON_NODE_ID", "local")
	peer := nodeProfile{NodeCapacity: NodeCapacity{NodeID: "peer"},
		Link: &linkProfile{Outbound: &linkDirection{ThroughputBps: 100e6}}}
	if got := estimatedMoveCostS(peer, fabricJobSpec{BytesToMove: 125_000_000, MemoryMB: 1024}); got != 11 {
		t.Fatalf("cost = %v s, want 11", got)
	}
}

// TestOutboundBpsEstimateUsesDirectionAndFallback rejects inbound substitution,
// ignores stale outbound rates, and keeps unknown peers conservative.
func TestOutboundBpsEstimateUsesDirectionAndFallback(t *testing.T) {
	t.Setenv("NOVACRON_NODE_ID", "local")
	fresh := nodeProfile{
		NodeCapacity: NodeCapacity{NodeID: "peer"},
		Link: &linkProfile{
			RTTMS:    2,
			RTTStale: false,
			Inbound:  &linkDirection{ThroughputBps: 9e9},
			Outbound: &linkDirection{ThroughputBps: 80e6},
		},
	}
	if got := outboundBpsEstimate(fresh); got != 80e6 {
		t.Fatalf("fresh outbound rate = %v, want 80 Mbps despite 9 Gbps inbound", got)
	}

	stale := nodeProfile{
		NodeCapacity: NodeCapacity{NodeID: "peer"},
		Link: &linkProfile{
			RTTMS:    100,
			RTTStale: false,
			Inbound:  &linkDirection{ThroughputBps: 1e9},
			Outbound: &linkDirection{ThroughputBps: 2e9, Stale: true},
		},
	}
	if got := outboundBpsEstimate(stale); got != 1e7 {
		t.Fatalf("stale outbound estimate = %v, want 10 Mbps RTT fallback", got)
	}
	if got := outboundBpsEstimate(nodeProfile{NodeCapacity: NodeCapacity{NodeID: "peer"}}); got != 1e7 {
		t.Fatalf("unknown peer estimate = %v, want conservative 10 Mbps", got)
	}
	stale.Link.RTTStale = true
	if got := outboundBpsEstimate(stale); got != 1e7 {
		t.Fatalf("stale RTT fallback = %v, want conservative 10 Mbps", got)
	}
	if got := outboundBpsEstimate(nodeProfile{NodeCapacity: NodeCapacity{NodeID: "local"}}); got != 1e9 {
		t.Fatalf("local estimate = %v, want local 1 Gbps baseline", got)
	}
}

// TestRemoteStatusEffectiveStatus maps peer-reported driver truth onto job
// outcomes, including the killed-vs-finished distinction.
func TestRemoteStatusEffectiveStatus(t *testing.T) {
	zero := 0
	three := 3
	cases := []struct {
		name   string
		remote remoteVMStatus
		stored string
		want   string
	}{
		{"running", remoteVMStatus{State: "running"}, jobStatusRunning, jobStatusRunning},
		{"exited zero", remoteVMStatus{State: "stopped", ExitCode: &zero}, jobStatusRunning, jobStatusCompleted},
		{"exited nonzero", remoteVMStatus{State: "stopped", ExitCode: &three}, jobStatusRunning, jobStatusFailed},
		{"failed state", remoteVMStatus{State: "failed"}, jobStatusRunning, jobStatusFailed},
		{"unknown keeps stored", remoteVMStatus{State: "unknown"}, jobStatusRunning, jobStatusRunning},
		{"stopped without code keeps stored running", remoteVMStatus{State: "stopped"}, jobStatusRunning, jobStatusCompleted},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if got := tc.remote.effectiveStatus(tc.stored); got != tc.want {
				t.Fatalf("effectiveStatus = %q, want %q", got, tc.want)
			}
		})
	}
}

// TestClampJobMemory bounds the placement inputs.
func TestClampJobMemory(t *testing.T) {
	if clampJobMemory(0) != 128 {
		t.Fatal("zero memory must default to 128 MB")
	}
	if clampJobMemory(1<<30) != 32768 {
		t.Fatal("oversized memory must clamp to 32768 MB")
	}
	if clampJobMemory(512) != 512 {
		t.Fatal("valid memory must pass through")
	}
}

// TestFabricJobNameStable: an unnamed job gets a deterministic prefix from the
// command and the job id, so it is identifiable in the VM list.
func TestFabricJobNameStable(t *testing.T) {
	spec := fabricJobSpec{Command: "/usr/bin/env"}
	got := fabricJobName(spec, "01234567-89ab-cdef-0123-456789abcdef")
	if got == "" || got[:11] != "fabric-job-" {
		t.Fatalf("unexpected job name %q", got)
	}
	if named := fabricJobName(fabricJobSpec{Command: "x", Name: "explicit"}, "01234567-89ab-cdef-0123-456789abcdef"); named != "explicit" {
		t.Fatalf("explicit name not honored: %q", named)
	}
}

// Cross-node jobs have no executor VM row in the submitter's database. Their
// persisted organization must still be returned for tenant authorization.
func TestGetFabricJobUsesPersistedOrganization(t *testing.T) {
	db, mock, err := sqlmock.New()
	if err != nil {
		t.Fatalf("sqlmock: %v", err)
	}
	defer db.Close()

	created := time.Now().UTC()
	mock.ExpectQuery(regexp.QuoteMeta(`
		SELECT j.id, j.vm_id, j.node_id, j.command, COALESCE(j.name,''), j.status, COALESCE(j.error,''), COALESCE(j.placed_by,''), j.created_at,
		       j.organization_id
		FROM fabric_jobs j
		WHERE j.id = $1`)).
		WithArgs("job-1").
		WillReturnRows(sqlmock.NewRows([]string{
			"id", "vm_id", "node_id", "command", "name", "status", "error", "placed_by", "created_at", "organization_id",
		}).AddRow("job-1", "vm-on-peer", "node-b", "echo hi", "job", jobStatusRunning, "", "pin", created, "org-a"))

	job, org, err := getFabricJob(t.Context(), db, "job-1")
	if err != nil {
		t.Fatalf("getFabricJob: %v", err)
	}
	if job.VMID != "vm-on-peer" || org.String != "org-a" || !org.Valid {
		t.Fatalf("cross-node job ownership = vm %q org %#v, want vm-on-peer/org-a", job.VMID, org)
	}
	if !orgVisible("org-a", org) || orgVisible("org-b", org) {
		t.Fatalf("job org visibility should allow org-a and hide org-b")
	}
	if err := mock.ExpectationsWereMet(); err != nil {
		t.Fatalf("unmet sql expectations: %v", err)
	}
}

// Scoped listings retain jobs whose VM lives only in a remote node's database.
func TestListFabricJobsFiltersByPersistedOrganization(t *testing.T) {
	db, mock, err := sqlmock.New()
	if err != nil {
		t.Fatalf("sqlmock: %v", err)
	}
	defer db.Close()

	query := regexp.QuoteMeta(`
		SELECT id, vm_id, node_id, command, COALESCE(name,''), status, COALESCE(error,''), COALESCE(placed_by,''), created_at
		FROM fabric_jobs WHERE organization_id = $1
		ORDER BY created_at DESC LIMIT 200`)
	created := time.Now().UTC()
	mock.ExpectQuery(query).WithArgs("org-a").
		WillReturnRows(sqlmock.NewRows([]string{"id", "vm_id", "node_id", "command", "name", "status", "error", "placed_by", "created_at"}).
			AddRow("job-1", "vm-on-peer", "node-b", "echo hi", "job", jobStatusRunning, "", "pin", created))
	mock.ExpectQuery(query).WithArgs("org-b").
		WillReturnRows(sqlmock.NewRows([]string{"id", "vm_id", "node_id", "command", "name", "status", "error", "placed_by", "created_at"}))

	jobs, err := listFabricJobs(t.Context(), db, nil, "org-a", false)
	if err != nil || len(jobs) != 1 || jobs[0].VMID != "vm-on-peer" {
		t.Fatalf("org-a cross-node jobs = %#v, err=%v", jobs, err)
	}
	jobs, err = listFabricJobs(t.Context(), db, nil, "org-b", false)
	if err != nil || len(jobs) != 0 {
		t.Fatalf("org-b should not see org-a job: %#v, err=%v", jobs, err)
	}
	if err := mock.ExpectationsWereMet(); err != nil {
		t.Fatalf("unmet sql expectations: %v", err)
	}
}
func TestFabricJobSubmissionUsesFreshOutboundMeasurement(t *testing.T) {
	t.Setenv("NOVACRON_NODE_ID", "local")
	nodeCredentialsTestEnv(t, "cluster-secret", "peer-a=peer-secret")

	now := time.Now().UTC()
	link, err := json.Marshal(struct {
		Inbound  linkMeasurement `json:"inbound"`
		Outbound linkMeasurement `json:"outbound"`
	}{
		Inbound: linkMeasurement{
			ThroughputBps: 4e6,
			ProbeBytes:    1 << 20,
			MeasuredAt:    now.Format(time.RFC3339Nano),
		},
		Outbound: linkMeasurement{
			ThroughputBps: 2e9,
			ProbeBytes:    1 << 20,
			MeasuredAt:    now.Format(time.RFC3339Nano),
		},
	})
	if err != nil {
		t.Fatalf("marshal link profile: %v", err)
	}

	peer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		secret := r.Header.Get("X-Migration-Secret")
		if secret != "peer-secret" && secret != "cluster-secret" {
			w.WriteHeader(http.StatusForbidden)
			return
		}
		switch r.URL.Path {
		case "/internal/cluster/capacity":
			_ = json.NewEncoder(w).Encode(NodeCapacity{
				NodeID: "peer-a", Cores: 4, MemTotalMB: 8192, Reachable: true,
			})
		case "/internal/vms/create":
			w.WriteHeader(http.StatusCreated)
			_ = json.NewEncoder(w).Encode(map[string]string{
				"id": "remote-job-vm", "node_id": "peer-a", "state": "stopped",
			})
		case "/internal/fabric/vm-start":
			w.WriteHeader(http.StatusOK)
		default:
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	defer peer.Close()

	vmManager := newStubVMManager(t)
	defer vmManager.Stop()
	vmManager.RegisterMigrationPeer("peer-a", joinTestRequestAddr(t, peer.URL))

	db, mock, err := sqlmock.New()
	if err != nil {
		t.Fatalf("sqlmock: %v", err)
	}
	defer db.Close()
	mock.ExpectQuery(regexp.QuoteMeta(`SELECT node_id, last_rtt_ms, last_heartbeat, COALESCE(link, '{}'::jsonb) FROM cluster_peers`)).
		WillReturnRows(sqlmock.NewRows([]string{"node_id", "last_rtt_ms", "last_heartbeat", "link"}).
			AddRow("peer-a", 1.0, now, link))
	mock.ExpectExec("INSERT INTO fabric_jobs").
		WithArgs(sqlmock.AnyArg(), sqlmock.AnyArg(), sqlmock.AnyArg(), sqlmock.AnyArg(),
			sqlmock.AnyArg(), sqlmock.AnyArg(), sqlmock.AnyArg(), sqlmock.AnyArg()).
		WillReturnResult(sqlmock.NewResult(1, 1))

	apiRouter := mux.NewRouter()
	registerFabricJobRoutes(apiRouter, db, vmManager, t.TempDir())
	requestBody, err := json.Marshal(fabricJobSpec{
		Command: "/bin/true", BytesToMove: 1 << 30, MemoryMB: 128,
	})
	if err != nil {
		t.Fatalf("marshal job request: %v", err)
	}
	response := httptest.NewRecorder()
	apiRouter.ServeHTTP(response, workUnitAdminRequest(httptest.NewRequest(http.MethodPost, "/compute/jobs", bytes.NewReader(requestBody))))
	if response.Code != http.StatusCreated {
		t.Fatalf("POST /compute/jobs status = %d, body %s", response.Code, response.Body)
	}

	var got struct {
		NodeID    string            `json:"node_id"`
		Placement placementDecision `json:"placement"`
	}
	if err := json.Unmarshal(response.Body.Bytes(), &got); err != nil {
		t.Fatalf("decode job submission: %v", err)
	}
	if got.NodeID != "peer-a" || got.Placement.Decision != "cost" ||
		got.Placement.Reason != "lowest estimated cost (4.420s): transfer 1073741824 bytes over outbound measured 2000.0 Mbps link" {
		t.Fatalf("placement = %+v, want peer-a chosen from 2 Gbps outbound (not 4 Mbps inbound)", got)
	}
	if err := mock.ExpectationsWereMet(); err != nil {
		t.Fatalf("unmet SQL expectations: %v", err)
	}
}

// TestFabricJobSubmissionRejectsNonAdmin proves the admin-only gate on
// POST /compute/jobs: a viewer (or unauthenticated) request is rejected with
// 403 before any placement or DB work occurs. This locks in the fix for the
// Advisor 4 bypass where /compute/jobs was an unguarded Process-driver entry.
//
// The trusted-operator marker is deliberately NOT required for this
// rejection: the role check runs first, so a non-admin is told 403 (the reason
// that actually matters) rather than 400 (missing opt-in header).
func TestFabricJobSubmissionRejectsNonAdmin(t *testing.T) {
	db, _, err := sqlmock.New()
	if err != nil {
		t.Fatalf("sqlmock: %v", err)
	}
	defer db.Close()

	apiRouter := mux.NewRouter()
	registerFabricJobRoutes(apiRouter, db, nil, t.TempDir())

	body, _ := json.Marshal(fabricJobSpec{Command: "/bin/true", MemoryMB: 128})
	for _, role := range []string{"", "viewer", "user"} {
		req := httptest.NewRequest(http.MethodPost, "/compute/jobs", bytes.NewReader(body))
		if role != "" {
			req = req.WithContext(context.WithValue(req.Context(), "role", role))
		}
		rec := httptest.NewRecorder()
		apiRouter.ServeHTTP(rec, req)
		if rec.Code != http.StatusForbidden {
			t.Fatalf("role=%q: expected 403, got %d body=%s", role, rec.Code, rec.Body.String())
		}
	}
}

// TestFabricJobSubmissionRequiresTrustedOperatorHeader proves the second gate
// on POST /compute/jobs: an admin who did NOT send the trusted-operator marker
// is refused with 400, because that route runs the workload as a native
// process in the api-server's account (no sandbox) and the caller must opt in
// to that explicitly.
//
// The marker is an intent flag, not a security control: the admin role is
// what authorizes the call, and the server cannot verify who sent the header.
func TestFabricJobSubmissionRequiresTrustedOperatorHeader(t *testing.T) {
	db, _, err := sqlmock.New()
	if err != nil {
		t.Fatalf("sqlmock: %v", err)
	}
	defer db.Close()

	apiRouter := mux.NewRouter()
	registerFabricJobRoutes(apiRouter, db, nil, t.TempDir())

	body, _ := json.Marshal(fabricJobSpec{Command: "/bin/true", MemoryMB: 128})

	// Admin WITHOUT the marker -> 400, and the message names the header.
	req := httptest.NewRequest(http.MethodPost, "/compute/jobs", bytes.NewReader(body))
	req = req.WithContext(context.WithValue(req.Context(), "role", "admin"))
	rec := httptest.NewRecorder()
	apiRouter.ServeHTTP(rec, req)
	if rec.Code != http.StatusBadRequest {
		t.Fatalf("admin without the marker: expected 400, got %d body=%s", rec.Code, rec.Body.String())
	}
	if !strings.Contains(rec.Body.String(), trustedOperatorHeader) {
		t.Fatalf("the 400 must name the missing header, got %s", rec.Body.String())
	}

	// A non-admin WITH the marker is still refused with 403: the marker
	// grants nothing on its own.
	viewerReq := httptest.NewRequest(http.MethodPost, "/compute/jobs", bytes.NewReader(body))
	viewerReq.Header.Set(trustedOperatorHeader, "1")
	viewerReq = viewerReq.WithContext(context.WithValue(viewerReq.Context(), "role", "viewer"))
	viewerRec := httptest.NewRecorder()
	apiRouter.ServeHTTP(viewerRec, viewerReq)
	if viewerRec.Code != http.StatusForbidden {
		t.Fatalf("viewer with the marker: expected 403, got %d body=%s", viewerRec.Code, viewerRec.Body.String())
	}
}
