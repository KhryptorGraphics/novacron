package novacron

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"testing/synctest"
	"time"
)

// recorder is a fake api-server: handlers by "METHOD path", and the last
// request seen for each.
type recorder struct {
	mu       sync.Mutex
	handlers map[string]func(w http.ResponseWriter, r *http.Request, body []byte)
	seen     map[string]*http.Request
	bodies   map[string][]byte
}

func newRecorder(t *testing.T) (*recorder, *Client) {
	t.Helper()
	rec := &recorder{
		handlers: map[string]func(http.ResponseWriter, *http.Request, []byte){},
		seen:     map[string]*http.Request{},
		bodies:   map[string][]byte{},
	}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		key := r.Method + " " + r.URL.Path
		rec.mu.Lock()
		rec.seen[key] = r
		rec.bodies[key] = body
		h := rec.handlers[key]
		rec.mu.Unlock()
		if h == nil {
			w.WriteHeader(http.StatusNotFound)
			_, _ = w.Write([]byte(`{"error":"no route ` + key + `"}`))
			return
		}
		w.Header().Set("Content-Type", "application/json")
		h(w, r, body)
	}))
	t.Cleanup(srv.Close)
	c, err := NewClient(srv.URL)
	if err != nil {
		t.Fatal(err)
	}
	return rec, c
}

func (r *recorder) on(key string, status int, answer string) {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.handlers[key] = func(w http.ResponseWriter, _ *http.Request, _ []byte) {
		w.WriteHeader(status)
		_, _ = w.Write([]byte(answer))
	}
}

func (r *recorder) request(key string) (*http.Request, map[string]interface{}) {
	r.mu.Lock()
	defer r.mu.Unlock()
	var body map[string]interface{}
	_ = json.Unmarshal(r.bodies[key], &body)
	return r.seen[key], body
}

const loginAnswer = `{"token":"access-1","refreshToken":"refresh-1","expiresAt":"2026-12-05T12:00:00Z",
	"user":{"id":"u-1","email":"admin@example.com","role":"admin","roles":["admin"]},"session":{"id":"s-1"}}`

// slowTransport answers after the given time unless the request is cancelled
// first, like a server working on a migration.
type slowTransport time.Duration

func (d slowTransport) RoundTrip(r *http.Request) (*http.Response, error) {
	select {
	case <-time.After(time.Duration(d)):
		return &http.Response{StatusCode: http.StatusOK, Header: http.Header{}, Body: io.NopCloser(strings.NewReader("{}"))}, nil
	case <-r.Context().Done():
		return nil, r.Context().Err()
	}
}

func TestRequestDeadlines(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		c, err := NewClient("http://api.test")
		if err != nil {
			t.Fatal(err)
		}
		c.httpClient.Transport = slowTransport(2 * time.Minute)

		ctx, cancel := context.WithTimeout(t.Context(), 10*time.Minute)
		defer cancel()
		if _, err := c.MigrateVM(ctx, "vm-1", "fab-b"); err != nil {
			t.Errorf("a 2 minute call with a 10 minute deadline: %v", err)
		}

		start := time.Now()
		_, err = c.MigrateVM(context.Background(), "vm-1", "fab-b")
		if !errors.Is(err, context.DeadlineExceeded) || time.Since(start) != 30*time.Second {
			t.Errorf("without a deadline: %v after %v, want the 30 s default", err, time.Since(start))
		}
	})
}

func TestNewClientRejectsBadURL(t *testing.T) {
	for _, u := range []string{"", "localhost:8090", "ftp://x", "http://"} {
		if _, err := NewClient(u); err == nil {
			t.Errorf("NewClient(%q) accepted", u)
		}
	}
}

func TestLoginStoresSessionAndAuthenticatesLaterCalls(t *testing.T) {
	rec, c := newRecorder(t)
	rec.on("POST /api/auth/login", 200, loginAnswer)
	rec.on("GET /api/v1/vms", 200, `{"vms":[{"id":"vm-1","name":"web","state":"running","vcpus":2,"memory_mb":1024,"disk_gb":10,"node_id":null,"organization_id":"org-1"}],"limit":1000,"offset":0,"has_more":false}`)

	s, err := c.Login(context.Background(), "admin@example.com", "pw")
	if err != nil {
		t.Fatal(err)
	}
	if s.User.Role != "admin" || c.Token() != "access-1" {
		t.Errorf("session = %+v, token %q", s, c.Token())
	}
	if want := time.Date(2026, 12, 5, 12, 0, 0, 0, time.UTC); !c.TokenExpiresAt().Equal(want) {
		t.Errorf("expiry = %v", c.TokenExpiresAt())
	}
	_, body := rec.request("POST /api/auth/login")
	if body["email"] != "admin@example.com" || body["username"] != nil || body["password"] != "pw" {
		t.Errorf("login body = %v", body)
	}

	vms, err := c.ListVMs(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	if len(vms) != 1 || vms[0].NodeID != nil || *vms[0].OrganizationID != "org-1" {
		t.Errorf("vms = %+v", vms)
	}
	req, _ := rec.request("GET /api/v1/vms")
	if req.Header.Get("Authorization") != "Bearer access-1" {
		t.Errorf("Authorization = %q", req.Header.Get("Authorization"))
	}
}

func TestLoginUsernameAndTwoFactor(t *testing.T) {
	rec, c := newRecorder(t)
	rec.on("POST /api/auth/login", 200, `{"requires_2fa":true,"temp_token":"temp-1","expiresAt":"2026-12-05T12:00:00Z"}`)
	rec.on("POST /api/auth/2fa/verify-login", 200, loginAnswer)

	_, err := c.Login(context.Background(), "admin", "pw")
	var tf *TwoFactorRequiredError
	if !errors.As(err, &tf) || tf.TempToken != "temp-1" {
		t.Fatalf("err = %v", err)
	}
	if c.Token() != "" {
		t.Errorf("a 2FA challenge must not set a token")
	}
	if _, body := rec.request("POST /api/auth/login"); body["username"] != "admin" || body["email"] != nil {
		t.Errorf("login body = %v", body)
	}

	if _, err := c.VerifyTwoFactor(context.Background(), tf.TempToken, "123456", false); err != nil {
		t.Fatal(err)
	}
	if _, body := rec.request("POST /api/auth/2fa/verify-login"); body["temp_token"] != "temp-1" || body["code"] != "123456" {
		t.Errorf("verify body = %v", body)
	}
	if c.Token() != "access-1" {
		t.Errorf("token after 2FA = %q", c.Token())
	}
}

func TestRefreshRotatesTheRefreshToken(t *testing.T) {
	rec, c := newRecorder(t)
	if _, err := c.Refresh(context.Background()); !errors.Is(err, ErrNoRefreshToken) {
		t.Fatalf("refresh before login: %v", err)
	}
	rec.on("POST /api/auth/login", 200, loginAnswer)
	rec.on("POST /api/auth/refresh", 200, `{"token":"access-2","refreshToken":"refresh-2","expiresAt":"2026-12-05T13:00:00Z","user":{}}`)
	rec.on("POST /api/auth/logout", 200, `{}`)

	if _, err := c.Login(context.Background(), "a@b.c", "pw"); err != nil {
		t.Fatal(err)
	}
	if _, err := c.Refresh(context.Background()); err != nil {
		t.Fatal(err)
	}
	if _, body := rec.request("POST /api/auth/refresh"); body["refreshToken"] != "refresh-1" {
		t.Errorf("refresh body = %v", body)
	}
	if c.Token() != "access-2" {
		t.Errorf("token = %q", c.Token())
	}
	// Logout must present the rotated token, not the spent one.
	if err := c.Logout(context.Background()); err != nil {
		t.Fatal(err)
	}
	if _, body := rec.request("POST /api/auth/logout"); body["refreshToken"] != "refresh-2" {
		t.Errorf("logout body = %v", body)
	}
	if c.Token() != "" {
		t.Errorf("token after logout = %q", c.Token())
	}
}

func TestAPIErrorCarriesServerReason(t *testing.T) {
	rec, c := newRecorder(t)
	rec.on("GET /api/v1/vms/vm-x", 404, `{"error":"vm not found"}`)
	rec.on("POST /api/v1/vms", 500, `upstream exploded`)
	rec.on("POST /api/v1/vms/vm-1/start", 409, `{"code":"conflict","message":"vm is migrating"}`)

	_, err := c.GetVM(context.Background(), "vm-x")
	if !IsNotFound(err) || !strings.Contains(err.Error(), "vm not found") {
		t.Errorf("get: %v", err)
	}
	_, err = c.CreateVM(context.Background(), CreateVMRequest{Name: "x"})
	var apiErr *APIError
	if !errors.As(err, &apiErr) || apiErr.StatusCode != 500 || apiErr.Message != "upstream exploded" {
		t.Errorf("create: %#v", err)
	}
	if _, err := c.PowerVM(context.Background(), "vm-1", Start); err == nil || !strings.Contains(err.Error(), "vm is migrating") {
		t.Errorf("start: %v", err)
	}
}

func TestVMRequestShapes(t *testing.T) {
	rec, c := newRecorder(t)
	rec.on("POST /api/v1/vms", 201, `{"id":"vm-9","name":"api","state":"running","node_id":"fab-b","placed_on":"fab-b","placed_by":"bandwidth"}`)
	rec.on("POST /api/v1/vms/vm-9/migrate", 200, `{"id":"vm-9","state":"migrated","node_id":"fab-a","warnings":["arch differs"]}`)
	rec.on("GET /api/v1/vms/vm-9/metrics", 204, ``)
	rec.on("DELETE /api/v1/vms/vm-9", 200, `{"id":"vm-9","status":"deleted"}`)

	vm, err := c.CreateVM(context.Background(), CreateVMRequest{Name: "api", VCPUs: 2, MemoryMB: 512, DiskSizeGB: 3, PCIDevices: []string{"0000:01:00.0"}})
	if err != nil || vm.PlacedBy != "bandwidth" {
		t.Fatalf("create = %+v, %v", vm, err)
	}
	_, body := rec.request("POST /api/v1/vms")
	if body["name"] != "api" || body["vcpus"] != 2.0 || body["disk_size_gb"] != 3.0 || body["node_id"] != nil {
		t.Errorf("create body = %v", body)
	}
	if devices, _ := body["pci_devices"].([]any); len(devices) != 1 || devices[0] != "0000:01:00.0" {
		t.Errorf("create body pci_devices = %v", body["pci_devices"])
	}

	m, err := c.MigrateVM(context.Background(), "vm-9", "fab-a")
	if err != nil || m.NodeID != "fab-a" || len(m.Warnings) != 1 {
		t.Errorf("migrate = %+v, %v", m, err)
	}
	if _, body := rec.request("POST /api/v1/vms/vm-9/migrate"); body["target_node"] != "fab-a" {
		t.Errorf("migrate body = %v", body)
	}

	metrics, err := c.GetVMMetrics(context.Background(), "vm-9")
	if err != nil || metrics != nil {
		t.Errorf("metrics with 204 = %+v, %v; want nil, nil", metrics, err)
	}
	if err := c.DeleteVM(context.Background(), "vm-9"); err != nil {
		t.Error(err)
	}
}

func TestBackupsAndFabric(t *testing.T) {
	rec, c := newRecorder(t)
	rec.on("GET /api/v1/vms/vm-1/backups", 200, `{"backups":[{"id":"b-1","vm_id":"vm-1","status":"completed","completed_at":"2026-12-05T10:00:00Z"}],"limit":10000,"truncated":true}`)
	rec.on("POST /api/v1/backups/b-1/restore", 201, `{"id":"vm-2","name":"copy","restored_from":"b-1"}`)
	rec.on("POST /api/compute/jobs", 201, `{"job_id":"j-1","vm_id":"vm-3","node_id":"fab-a","status":"running","placement":{"decision":"local","reason":"r"}}`)
	rec.on("GET /api/billing/invoices", 200, `{"invoices":[{"id":"i-1","number":"INV-202612-AB","total_cents":1234,"status":"open"}]}`)

	backups, truncated, err := c.ListBackups(context.Background(), "vm-1")
	if err != nil || !truncated || len(backups) != 1 || *backups[0].CompletedAt == "" {
		t.Fatalf("backups = %+v, truncated %v, %v", backups, truncated, err)
	}
	if req, _ := rec.request("GET /api/v1/vms/vm-1/backups"); req.URL.RawQuery != "limit=10000" {
		t.Errorf("backup list query = %q", req.URL.RawQuery)
	}
	vm, err := c.RestoreBackup(context.Background(), "b-1", "copy", "fab-c")
	if err != nil || vm.RestoredFrom != "b-1" {
		t.Errorf("restore = %+v, %v", vm, err)
	}
	if _, body := rec.request("POST /api/v1/backups/b-1/restore"); body["name"] != "copy" || body["node_id"] != "fab-c" {
		t.Errorf("restore body = %v", body)
	}

	sub, err := c.SubmitJob(context.Background(), JobSpec{Command: "/bin/true"})
	if err != nil || sub.Placement.Decision != "local" {
		t.Errorf("submit = %+v, %v", sub, err)
	}
	if req, _ := rec.request("POST /api/compute/jobs"); req.Header.Get(TrustedOperatorHeader) == "" {
		t.Errorf("job submit must send %s", TrustedOperatorHeader)
	}

	inv, err := c.ListInvoices(context.Background(), "", "open")
	if err != nil || len(inv) != 1 || inv[0].TotalCents != 1234 {
		t.Errorf("invoices = %+v, %v", inv, err)
	}
	if req, _ := rec.request("GET /api/billing/invoices"); req.URL.RawQuery != "limit=500&offset=0&status=open" {
		t.Errorf("invoice query = %q", req.URL.RawQuery)
	}
}

func TestMarketplaceQuery(t *testing.T) {
	rec, c := newRecorder(t)
	rec.on("GET /api/marketplace/offers", 200, `{"offers":[{"id":"o-1","title":"Big box","usd_per_vcpu_hour":0.027,"node":null,"link":null}]}`)

	offers, err := c.ListOffers(context.Background(), OfferFilter{Arch: "x86_64", MinVCPUs: 2, MaxPrice: 0.05, Sort: "rating", Mine: true})
	if err != nil || len(offers) != 1 || offers[0].Node != nil {
		t.Fatalf("offers = %+v, %v", offers, err)
	}
	req, _ := rec.request("GET /api/marketplace/offers")
	q := req.URL.Query()
	if q.Get("arch") != "x86_64" || q.Get("min_vcpus") != "2" || q.Get("max_price") != "0.05" || q.Get("sort") != "rating" || q.Get("mine") != "1" || q.Has("q") {
		t.Errorf("query = %q", req.URL.RawQuery)
	}
}

func TestTransfers(t *testing.T) {
	rec, c := newRecorder(t)
	rec.on("POST /api/transfers", 202, `{"transfer_id":"t-1","status":"queued","eta_seconds":12.5,"queue_position":1,
		"compression":"none","decision_inputs":{"link_bps":0,"link_measured":false,"reason":"r"},"warnings":["arch differs"]}`)
	rec.on("GET /api/transfers", 200, `{"transfers":[{"transfer_id":"t-1","status":"completed","measured_bps":1048576.5,
		"created_at":"2026-12-01T10:00:00Z","finished_at":"2026-12-01T10:00:05Z"}]}`)
	rec.on("GET /api/transfers/t-1", 200, `{"transfer_id":"t-1","status":"failed","error":"boom"}`)

	sub, err := c.SubmitTransfer(context.Background(), TransferRequest{VMID: "vm-1", TargetNode: "fab-b"})
	if err != nil || sub.TransferID != "t-1" || *sub.ETASeconds != 12.5 || len(sub.Warnings) != 1 {
		t.Fatalf("submit = %+v, %v", sub, err)
	}
	_, body := rec.request("POST /api/transfers")
	if len(body) != 3 || body["kind"] != "migration" || body["vm_id"] != "vm-1" || body["target_node"] != "fab-b" {
		t.Errorf("submit body = %v", body)
	}
	list, err := c.ListTransfers(context.Background())
	if err != nil || len(list) != 1 || list[0].MeasuredBps != 1048576.5 || list[0].FinishedAt == nil {
		t.Errorf("list = %+v, %v", list, err)
	}
	if got, err := c.GetTransfer(context.Background(), "t-1"); err != nil || got.Error != "boom" {
		t.Errorf("get = %+v, %v", got, err)
	}
}

func TestListImagesAsksTheNamedNode(t *testing.T) {
	rec, c := newRecorder(t)
	rec.on("GET /api/images", 200, `{"images":[{"name":"cirros.qcow2","size_bytes":21430272,"format":"qcow2"}]}`)

	images, err := c.ListImages(context.Background(), "fab-b")
	if err != nil || len(images) != 1 || images[0].Name != "cirros.qcow2" || images[0].SizeBytes != 21430272 {
		t.Fatalf("images = %+v, %v", images, err)
	}
	if req, _ := rec.request("GET /api/images"); req.URL.RawQuery != "node_id=fab-b" {
		t.Errorf("query = %q", req.URL.RawQuery)
	}
}
