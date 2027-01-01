package commands

import (
	"bytes"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"reflect"
	"strings"
	"testing"

	"github.com/novacron/cli/pkg/api"
	"github.com/novacron/cli/pkg/service"
)

// recordedRequest is the last request the test server received.
type recordedRequest struct {
	Method string
	Path   string
	Query  string
	Body   []byte
}

// startFabricServer starts an API test server that answers every request with
// status/body and records the request it received.
func startFabricServer(t *testing.T, status int, body string) (*httptest.Server, *recordedRequest) {
	t.Helper()

	recorded := &recordedRequest{}
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		payload, err := io.ReadAll(r.Body)
		if err != nil {
			t.Errorf("failed to read request body: %v", err)
		}
		recorded.Method, recorded.Path, recorded.Query, recorded.Body = r.Method, r.URL.Path, r.URL.RawQuery, payload

		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(status)
		_, _ = io.WriteString(w, body)
	}))
	t.Cleanup(server.Close)

	return server, recorded
}

// useFabricServer points the fabric commands at server for the test.
func useFabricServer(t *testing.T, server *httptest.Server) {
	t.Helper()

	client, err := api.NewClient(server.URL)
	if err != nil {
		t.Fatalf("api.NewClient: %v", err)
	}

	original := newFabricService
	newFabricService = func() (*service.FabricService, error) {
		return service.NewFabricService(client), nil
	}
	t.Cleanup(func() { newFabricService = original })
}

// runFabricCommand runs `novacron fabric <args...>` against server and returns
// what the command wrote.
func runFabricCommand(t *testing.T, server *httptest.Server, args ...string) (string, error) {
	t.Helper()
	useFabricServer(t, server)

	cmd := NewFabricCommand()
	var out bytes.Buffer
	cmd.SetOut(&out)
	cmd.SetErr(&out)
	cmd.SetArgs(args)

	err := cmd.Execute()

	return out.String(), err
}

// runRootJSON runs `novacron <args...> -o json` and decodes what it wrote.
// Building a fresh root afterwards restores the table format for later tests,
// which run without one.
func runRootJSON(t *testing.T, args ...string) map[string]interface{} {
	t.Helper()
	t.Cleanup(func() { NewRootCommand("test", "none", "never") })

	out, err := runRoot(t, "", append(args, "-o", "json")...)
	if err != nil {
		t.Fatalf("%v: %v", args, err)
	}
	var decoded map[string]interface{}
	if err := json.Unmarshal([]byte(out), &decoded); err != nil {
		t.Fatalf("%v -o json wrote %q: %v", args, out, err)
	}
	return decoded
}

func TestFabricSingleResultsHonourJSONOutput(t *testing.T) {
	tests := []struct {
		name    string
		payload string
		args    []string
		key     string
		want    interface{}
	}{
		{
			name:    "job submit",
			payload: `{"job_id":"job-1","vm_id":"vm-1","node_id":"node-b","status":"running"}`,
			args:    []string{"fabric", "job", "submit", "--command", "echo"},
			key:     "job_id", want: "job-1",
		},
		{
			name: "job status",
			payload: `{"job_id":"job-1","command":"echo","status":"failed","node_id":"node-a",
				"vm_id":"vm-1","exit_reason":"memory limit exceeded"}`,
			args: []string{"fabric", "job", "status", "job-1"},
			key:  "exit_reason", want: "memory limit exceeded",
		},
		{
			name:    "job cancel",
			payload: `{"cancelled":true,"status":"cancelled"}`,
			args:    []string{"fabric", "job", "cancel", "job-1"},
			key:     "cancelled", want: true,
		},
		{
			name:    "transfer",
			payload: `{"transfer_id":"tr-1","status":"completed","measured_bps":1234.5}`,
			args:    []string{"fabric", "transfer", "tr-1"},
			key:     "measured_bps", want: 1234.5,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			server, _ := startFabricServer(t, http.StatusOK, tt.payload)
			useFabricServer(t, server)

			if got := runRootJSON(t, tt.args...)[tt.key]; got != tt.want {
				t.Errorf("%s = %#v, want %#v", tt.key, got, tt.want)
			}
		})
	}
}

func TestFabricNodesOutput(t *testing.T) {
	tests := []struct {
		name    string
		payload string
		want    string
	}{
		{
			name: "local node without link and probed peer",
			payload: `{"nodes":[
				{"node_id":"node-a","arch":"arm64","cores":14,"mem_total_mb":125748,
				 "mem_allocated_mb":4096,"storage_total_gb":3752,"storage_free_gb":912,
				 "vm_count":1,"reachable":true,"link":null},
				{"node_id":"node-b","addr":"127.0.0.1:18091","arch":"arm64","cores":8,
				 "mem_total_mb":65536,"mem_allocated_mb":0,"storage_total_gb":1000,
				 "storage_free_gb":500,"vm_count":0,"reachable":true,
				 "link":{"rtt_ms":0.341,"last_heartbeat":"2026-09-20T11:29:24Z","rtt_stale":false,"stale":false,
				 "outbound":{"throughput_bps":100000000,"probe_bytes":1048576,"measured_at":"2026-09-20T11:29:24Z","stale":false},
				 "inbound":{"throughput_bps":90000000,"probe_bytes":1048576,"measured_at":"2026-09-20T11:29:24Z","stale":false}}}
			]}`,
			want: "NODE    ADDR             ARCH   CORES  MEM FREE   STORAGE FREE  REACHABLE  LINK\n" +
				"node-a  -                arm64  14     118.8 GiB  912.0 GiB     yes        -\n" +
				"node-b  127.0.0.1:18091  arm64  8      64.0 GiB   500.0 GiB     yes        0.34ms; out 100.0 Mbps; in 90.0 Mbps\n",
		},
		{
			name:    "unreachable peer with no capacity reported",
			payload: `{"nodes":[{"node_id":"node-c","addr":"10.0.0.5:18091","arch":"","cores":0,"mem_total_mb":0,"mem_allocated_mb":0,"storage_total_gb":0,"storage_free_gb":0,"vm_count":0,"reachable":false,"link":{"rtt_ms":12.5,"last_heartbeat":"2026-09-20T10:00:00Z","rtt_stale":true,"stale":true,"outbound":{"throughput_bps":12000000,"probe_bytes":1048576,"measured_at":"2026-09-20T09:00:00Z","stale":true}}}]}`,
			want: "NODE    ADDR            ARCH  CORES  MEM FREE  STORAGE FREE  REACHABLE  LINK\n" +
				"node-c  10.0.0.5:18091  -     0      0 B       0 B           no         12.50ms (stale); out 12.0 Mbps (stale); in unmeasured\n",
		},
		{
			name:    "no nodes",
			payload: `{"nodes":[]}`,
			want:    "No fabric nodes found\n",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			server, recorded := startFabricServer(t, http.StatusOK, tt.payload)

			out, err := runFabricCommand(t, server, "nodes")
			if err != nil {
				t.Fatalf("fabric nodes: %v", err)
			}

			if recorded.Method != http.MethodGet || recorded.Path != "/api/cluster/nodes" {
				t.Errorf("request = %s %s, want GET /api/cluster/nodes", recorded.Method, recorded.Path)
			}

			if out != tt.want {
				t.Errorf("output =\n%s\nwant\n%s", out, tt.want)
			}
		})
	}
}

func TestFabricJobsOutput(t *testing.T) {
	tests := []struct {
		name    string
		payload string
		want    string
	}{
		{
			name: "jobs from several nodes",
			payload: `{"jobs":[
				{"job_id":"job-1","name":"demo","command":"echo","status":"completed",
				 "node_id":"node-a","vm_id":"vm-1","created_at":"2026-09-20T11:29:24Z"},
				{"job_id":"job-2","command":"sleep","status":"running","status_stale":true,
				 "node_id":"node-b","vm_id":"vm-2","created_at":"2026-09-20T11:30:00Z",
				 "error":"none"}
			]}`,
			want: "JOB ID  NAME  STATUS           NODE    VM    COMMAND  CREATED\n" +
				"job-1   demo  completed        node-a  vm-1  echo     2026-09-20T11:29:24Z\n" +
				"job-2   -     running (stale)  node-b  vm-2  sleep    2026-09-20T11:30:00Z\n",
		},
		{
			name:    "no jobs",
			payload: `{"jobs":[]}`,
			want:    "No fabric jobs found\n",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			server, recorded := startFabricServer(t, http.StatusOK, tt.payload)

			out, err := runFabricCommand(t, server, "jobs")
			if err != nil {
				t.Fatalf("fabric jobs: %v", err)
			}

			if recorded.Method != http.MethodGet || recorded.Path != "/api/compute/jobs" {
				t.Errorf("request = %s %s, want GET /api/compute/jobs", recorded.Method, recorded.Path)
			}

			if out != tt.want {
				t.Errorf("output =\n%s\nwant\n%s", out, tt.want)
			}
		})
	}
}

func TestFabricJobSubmitRequest(t *testing.T) {
	const response = `{"job_id":"job-1","vm_id":"vm-1","node_id":"node-b","status":"running",
		"placement":{"decision":"locality","cost_estimate_s":0.125,"reason":"fewest bytes to move"}}`

	tests := []struct {
		name string
		args []string
		want map[string]interface{}
	}{
		{
			name: "command only",
			args: []string{"job", "submit", "--command", "echo"},
			want: map[string]interface{}{"command": "echo"},
		},
		{
			name: "every flag",
			args: []string{
				"job", "submit", "--name", "demo", "--command", "sh",
				"--arg", "-c", "--arg", "echo hi",
				"--env", "A=1", "--env", "B=2",
				"--node", "node-b", "--memory-mb", "256", "--vcpus", "2", "--bytes-to-move", "4096",
			},
			want: map[string]interface{}{
				"name":          "demo",
				"command":       "sh",
				"args":          []interface{}{"-c", "echo hi"},
				"env":           map[string]interface{}{"A": "1", "B": "2"},
				"node_id":       "node-b",
				"memory_mb":     float64(256),
				"vcpus":         float64(2),
				"bytes_to_move": float64(4096),
			},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			server, recorded := startFabricServer(t, http.StatusCreated, response)

			out, err := runFabricCommand(t, server, tt.args...)
			if err != nil {
				t.Fatalf("fabric job submit: %v", err)
			}

			if recorded.Method != http.MethodPost || recorded.Path != "/api/compute/jobs" {
				t.Errorf("request = %s %s, want POST /api/compute/jobs", recorded.Method, recorded.Path)
			}

			body := map[string]interface{}{}
			if err := json.Unmarshal(recorded.Body, &body); err != nil {
				t.Fatalf("request body %q: %v", recorded.Body, err)
			}
			if !reflect.DeepEqual(body, tt.want) {
				t.Errorf("request body = %#v, want %#v", body, tt.want)
			}

			want := "Job ID:      job-1\n" +
				"Status:      running\n" +
				"Node:        node-b\n" +
				"VM:          vm-1\n" +
				"Placement:   locality\n" +
				"Reason:      fewest bytes to move\n" +
				"Cost:        0.125s\n"
			if out != want {
				t.Errorf("output =\n%s\nwant\n%s", out, want)
			}
		})
	}
}

func TestFabricJobSubmitRejectsBadInput(t *testing.T) {
	tests := []struct {
		name    string
		args    []string
		wantErr string
	}{
		{
			name:    "missing command flag",
			args:    []string{"job", "submit"},
			wantErr: `required flag(s) "command" not set`,
		},
		{
			name:    "blank command",
			args:    []string{"job", "submit", "--command", "   "},
			wantErr: "--command is required",
		},
		{
			name:    "env without a value",
			args:    []string{"job", "submit", "--command", "echo", "--env", "NOEQUALS"},
			wantErr: `invalid --env "NOEQUALS": expected KEY=VALUE`,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			server, recorded := startFabricServer(t, http.StatusCreated, `{}`)

			_, err := runFabricCommand(t, server, tt.args...)
			if err == nil {
				t.Fatalf("expected an error containing %q", tt.wantErr)
			}
			if !strings.Contains(err.Error(), tt.wantErr) {
				t.Errorf("error = %q, want it to contain %q", err, tt.wantErr)
			}
			if recorded.Path != "" {
				t.Errorf("unexpected request %s %s with body %s", recorded.Method, recorded.Path, recorded.Body)
			}
		})
	}
}

func TestFabricJobSubmitSurfacesPlacementFailure(t *testing.T) {
	server, _ := startFabricServer(t, http.StatusServiceUnavailable,
		`{"error":"no node in the fabric can fit the job"}`)

	_, err := runFabricCommand(t, server, "job", "submit", "--command", "echo")
	if err == nil {
		t.Fatal("expected the 503 to fail the command")
	}
	if !strings.Contains(err.Error(), "no node in the fabric can fit the job") {
		t.Errorf("error = %q, want the server's reason", err)
	}
}

func TestFabricJobStatusOutput(t *testing.T) {
	tests := []struct {
		name     string
		payload  string
		wantPath string
		want     string
	}{
		{
			name: "completed job with captured output",
			payload: `{"job_id":"job-1","name":"demo","command":"echo","status":"completed",
				"node_id":"node-a","vm_id":"vm-1","created_at":"2026-09-20T11:29:24Z",
				"logs":{"stdout":"hello\nworld\n","stderr":""}}`,
			wantPath: "/api/compute/jobs/job-1",
			want: "Job ID:      job-1\n" +
				"Name:        demo\n" +
				"Command:     echo\n" +
				"Status:      completed\n" +
				"Node:        node-a\n" +
				"VM:          vm-1\n" +
				"Created:     2026-09-20T11:29:24Z\n" +
				"\n--- stdout (tail) ---\nhello\nworld\n" +
				"\n--- stderr (tail) ---\n(empty)\n",
		},
		{
			name: "failed job with an error, exit reason and unterminated output",
			payload: `{"job_id":"job-2","command":"false","status":"failed","node_id":"node-a",
				"vm_id":"vm-2","created_at":"2026-09-20T11:30:00Z","error":"exit status 1",
				"placed_by":"pinned","exit_reason":"memory limit exceeded",
				"logs":{"stdout":"","stderr":"boom"}}`,
			wantPath: "/api/compute/jobs/job-2",
			want: "Job ID:      job-2\n" +
				"Command:     false\n" +
				"Status:      failed\n" +
				"Node:        node-a\n" +
				"Placed by:   pinned\n" +
				"VM:          vm-2\n" +
				"Created:     2026-09-20T11:30:00Z\n" +
				"Error:       exit status 1\n" +
				"Exit reason: memory limit exceeded\n" +
				"\n--- stdout (tail) ---\n(empty)\n" +
				"\n--- stderr (tail) ---\nboom\n",
		},
		{
			name: "remote job whose logs could not be fetched",
			payload: `{"job_id":"job-3","command":"sleep","status":"running","node_id":"node-b",
				"vm_id":"vm-3","created_at":"2026-09-20T11:31:00Z",
				"logs":{"stdout":"","stderr":""},"logs_error":"peer unreachable"}`,
			wantPath: "/api/compute/jobs/job-3",
			want: "Job ID:      job-3\n" +
				"Command:     sleep\n" +
				"Status:      running\n" +
				"Node:        node-b\n" +
				"VM:          vm-3\n" +
				"Created:     2026-09-20T11:31:00Z\n" +
				"\nLogs unavailable: peer unreachable\n",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			server, recorded := startFabricServer(t, http.StatusOK, tt.payload)

			jobID := strings.TrimPrefix(tt.wantPath, "/api/compute/jobs/")
			out, err := runFabricCommand(t, server, "job", "status", jobID)
			if err != nil {
				t.Fatalf("fabric job status: %v", err)
			}

			if recorded.Method != http.MethodGet || recorded.Path != tt.wantPath {
				t.Errorf("request = %s %s, want GET %s", recorded.Method, recorded.Path, tt.wantPath)
			}

			if out != tt.want {
				t.Errorf("output =\n%s\nwant\n%s", out, tt.want)
			}
		})
	}
}

func TestFabricJobCancelOutput(t *testing.T) {
	tests := []struct {
		name    string
		payload string
		want    string
		wantErr string
	}{
		{
			name:    "cancelled",
			payload: `{"cancelled":true,"status":"cancelled"}`,
			want:    "Job job-1 cancelled (status cancelled)\n",
		},
		{
			name:    "failed to cancel",
			payload: `{"cancelled":false,"status":"failed-to-cancel","error":"job's node \"node-b\" is not registered"}`,
			wantErr: `job job-1 was not cancelled: job's node "node-b" is not registered`,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			server, recorded := startFabricServer(t, http.StatusOK, tt.payload)

			out, err := runFabricCommand(t, server, "job", "cancel", "job-1")

			if recorded.Method != http.MethodPost || recorded.Path != "/api/compute/jobs/job-1/cancel" {
				t.Errorf("request = %s %s, want POST /api/compute/jobs/job-1/cancel", recorded.Method, recorded.Path)
			}

			if tt.wantErr != "" {
				if err == nil || !strings.Contains(err.Error(), tt.wantErr) {
					t.Fatalf("error = %v, want it to contain %q", err, tt.wantErr)
				}
				return
			}

			if err != nil {
				t.Fatalf("fabric job cancel: %v", err)
			}
			if out != tt.want {
				t.Errorf("output = %q, want %q", out, tt.want)
			}
		})
	}
}

func TestFabricTransfersOutput(t *testing.T) {
	tests := []struct {
		name    string
		payload string
		want    string
	}{
		{
			name:    "no transfers",
			payload: `{"transfers":[]}`,
			want:    "No transfers found\n",
		},
		{
			name: "completed, queued and failed transfers",
			payload: `{"transfers":[
				{"transfer_id":"tr-1","target_node":"node-b","status":"completed","bytes_total":2147483648,
				 "bytes_moved":2147483648,"measured_bps":12582912.75,"compression":"zstd-multifd"},
				{"transfer_id":"tr-2","target_node":"node-b","status":"queued","bytes_total":0,"bytes_moved":0,
				 "measured_bps":0,"compression":"none","queue_position":1,"eta_seconds":85},
				{"transfer_id":"tr-3","target_node":"node-c","status":"failed","bytes_total":1024,"bytes_moved":0,
				 "measured_bps":0,"compression":"none","error":"target node \"node-c\" is not registered"}
			]}`,
			want: "TRANSFER ID  TARGET  STATUS     MOVED    TOTAL    RATE        ETA    COMPRESSION   ERROR\n" +
				"tr-1         node-b  completed  2.0 GiB  2.0 GiB  12.0 MiB/s  -      zstd-multifd  -\n" +
				"tr-2         node-b  queued     0 B      0 B      -           1m25s  none          -\n" +
				"tr-3         node-c  failed     0 B      1.0 KiB  -           -      none          target node \"node-c\" is not registered\n",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			server, recorded := startFabricServer(t, http.StatusOK, tt.payload)

			out, err := runFabricCommand(t, server, "transfers")
			if err != nil {
				t.Fatalf("fabric transfers: %v", err)
			}

			if recorded.Method != http.MethodGet || recorded.Path != "/api/transfers" {
				t.Errorf("request = %s %s, want GET /api/transfers", recorded.Method, recorded.Path)
			}

			if out != tt.want {
				t.Errorf("output =\n%s\nwant\n%s", out, tt.want)
			}
		})
	}
}

func TestFabricInvoicesOutput(t *testing.T) {
	tests := []struct {
		name    string
		payload string
		want    string
	}{
		{
			name:    "no invoices",
			payload: `{"invoices":[]}`,
			want:    "No invoices found\n",
		},
		{
			name: "open and paid invoices",
			payload: `{"invoices":[{"id":"inv-1","number":"INV-202610-ABCDEF01",
				"organization_id":"org-1","period_start":"2026-09-01T00:00:00Z","period_end":"2026-10-01T00:00:00Z",
				"currency":"usd","total_cents":1234,"status":"open","issued_at":"2026-10-01T00:00:00Z"},
				{"id":"inv-2","number":"INV-202609-ZZZZZZZZ","period_start":"2026-08-01T00:00:00Z",
				"period_end":"2026-09-01T00:00:00Z","total_cents":5000,"status":"paid"}]}`,
			want: "NUMBER               PERIOD                    TOTAL   STATUS\n" +
				"INV-202610-ABCDEF01  2026-09-01 -> 2026-10-01  $12.34  open\n" +
				"INV-202609-ZZZZZZZZ  2026-08-01 -> 2026-09-01  $50.00  paid\n",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			server, recorded := startFabricServer(t, http.StatusOK, tt.payload)

			out, err := runFabricCommand(t, server, "invoices")
			if err != nil {
				t.Fatalf("fabric invoices: %v", err)
			}

			if recorded.Method != http.MethodGet || recorded.Path != "/api/billing/invoices" {
				t.Errorf("request = %s %s, want GET /api/billing/invoices", recorded.Method, recorded.Path)
			}

			if out != tt.want {
				t.Errorf("output =\n%s\nwant\n%s", out, tt.want)
			}
		})
	}
}

func TestFabricTransferDetailOutput(t *testing.T) {
	// The server's whole fabricTransfer record of a finished migration.
	const payload = `{"transfer_id":"tr-9","kind":"migration","vm_id":"vm-1","target_node":"node-b",
		"migration_type":"live","status":"completed","bytes_total":2147483648,"bytes_moved":2147483648,
		"measured_bps":12582912.75,"compression":"zstd-multifd",
		"created_at":"2026-12-01T10:00:00Z","started_at":"2026-12-01T10:00:01Z","finished_at":"2026-12-01T10:02:51Z",
		"decision_inputs":{"link_bps":1000000,"link_measured":true,"sample_ratio":0.1,"sample_bytes":4096,
		"threshold_bps":125000000,"threshold_ratio":0.8,"reason":"slow link"}}`

	server, recorded := startFabricServer(t, http.StatusOK, payload)

	out, err := runFabricCommand(t, server, "transfer", "tr-9")
	if err != nil {
		t.Fatalf("fabric transfer: %v", err)
	}

	if recorded.Method != http.MethodGet || recorded.Path != "/api/transfers/tr-9" {
		t.Errorf("request = %s %s, want GET /api/transfers/tr-9", recorded.Method, recorded.Path)
	}

	want := "Transfer ID: tr-9\n" +
		"Kind:        migration\n" +
		"VM:          vm-1\n" +
		"Target:      node-b\n" +
		"Migration:   live\n" +
		"Status:      completed\n" +
		"Moved:       2.0 GiB / 2.0 GiB\n" +
		"Rate:        12.0 MiB/s\n" +
		"Compression: zstd-multifd\n" +
		"ETA:         -\n" +
		"Created:     2026-12-01T10:00:00Z\n" +
		"Started:     2026-12-01T10:00:01Z\n" +
		"Finished:    2026-12-01T10:02:51Z\n" +
		"Decision inputs:\n" +
		"  link_bps: 1000000\n" +
		"  link_measured: true\n" +
		"  reason: slow link\n" +
		"  sample_bytes: 4096\n" +
		"  sample_ratio: 0.1\n" +
		"  threshold_bps: 125000000\n" +
		"  threshold_ratio: 0.8\n"
	if out != want {
		t.Errorf("output =\n%s\nwant\n%s", out, want)
	}
}

func TestFabricTransferNotFoundSurfacesServerReason(t *testing.T) {
	server, _ := startFabricServer(t, http.StatusNotFound, `{"error":"transfer not found"}`)

	_, err := runFabricCommand(t, server, "transfer", "tr-missing")
	if err == nil {
		t.Fatal("expected a 404 to fail the command")
	}
	if !strings.Contains(err.Error(), "transfer not found") {
		t.Errorf("error = %q, want the server's reason", err)
	}
}
