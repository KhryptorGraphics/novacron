package commands

import (
	"bytes"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/novacron/cli/pkg/auth"
	"github.com/novacron/cli/pkg/config"
)

// fakeAuthServer is an api-server stand-in for the session routes. It records
// each request body by path and the bearer token of each GET /api/auth/me.
type fakeAuthServer struct {
	*httptest.Server
	mu        sync.Mutex
	bodies    map[string]map[string]interface{}
	meBearers []string
	// requires2FA makes /api/auth/login answer with a temp token.
	requires2FA bool
	// refreshed counts POST /api/auth/refresh calls.
	refreshed int
}

func (f *fakeAuthServer) body(path string) map[string]interface{} {
	f.mu.Lock()
	defer f.mu.Unlock()
	return f.bodies[path]
}

func (f *fakeAuthServer) bearers() []string {
	f.mu.Lock()
	defer f.mu.Unlock()
	return append([]string(nil), f.meBearers...)
}

func (f *fakeAuthServer) refreshCount() int {
	f.mu.Lock()
	defer f.mu.Unlock()
	return f.refreshed
}

func newFakeAuthServer(t *testing.T) *fakeAuthServer {
	t.Helper()
	f := &fakeAuthServer{bodies: map[string]map[string]interface{}{}}
	session := func(token, refresh string) map[string]interface{} {
		return map[string]interface{}{
			"token":        token,
			"refreshToken": refresh,
			"expiresAt":    time.Now().Add(time.Hour).UTC().Format(time.RFC3339),
			"user":         map[string]interface{}{"id": "u-1", "email": "admin@example.com", "role": "admin", "roles": []string{"admin"}},
		}
	}
	f.Server = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body map[string]interface{}
		_ = json.NewDecoder(r.Body).Decode(&body)
		f.mu.Lock()
		f.bodies[r.URL.Path] = body
		f.mu.Unlock()

		w.Header().Set("Content-Type", "application/json")
		switch r.URL.Path {
		case "/api/auth/login":
			if body["password"] != "s3cret" {
				w.WriteHeader(http.StatusUnauthorized)
				_, _ = w.Write([]byte(`{"error":"invalid credentials"}`))
				return
			}
			if f.requires2FA {
				_ = json.NewEncoder(w).Encode(map[string]interface{}{"requires_2fa": true, "temp_token": "temp-1"})
				return
			}
			_ = json.NewEncoder(w).Encode(session("access-1", "refresh-1"))
		case "/api/auth/2fa/verify-login":
			_ = json.NewEncoder(w).Encode(session("access-2fa", "refresh-2fa"))
		case "/api/auth/refresh":
			f.mu.Lock()
			f.refreshed++
			f.mu.Unlock()
			if body["refreshToken"] != "refresh-old" {
				w.WriteHeader(http.StatusUnauthorized)
				_, _ = w.Write([]byte(`{"error":"refresh token revoked"}`))
				return
			}
			_ = json.NewEncoder(w).Encode(session("access-new", "refresh-new"))
		case "/api/auth/logout":
			_, _ = w.Write([]byte(`{"loggedOut":true}`))
		case "/api/auth/me":
			f.mu.Lock()
			f.meBearers = append(f.meBearers, r.Header.Get("Authorization"))
			f.mu.Unlock()
			_ = json.NewEncoder(w).Encode(map[string]interface{}{
				"user":    map[string]interface{}{"id": "u-1", "email": "admin@example.com", "role": "admin", "roles": []string{"admin"}},
				"session": map[string]interface{}{"id": "s-1", "expiresAt": "2026-12-12T00:00:00Z"},
			})
		default:
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	t.Cleanup(f.Close)
	return f
}

// testConfigPath is the --config every runRoot passes, so no test reads or
// writes the user's ~/.novacron.
var testConfigPath string

// useTempConfig points --config at a fresh file for the duration of the test.
func useTempConfig(t *testing.T) string {
	t.Helper()
	old := testConfigPath
	testConfigPath = filepath.Join(t.TempDir(), "config.yaml")
	t.Cleanup(func() { testConfigPath = old })
	return testConfigPath
}

// runRoot runs `novacron <args...>` with stdin and returns combined output.
func runRoot(t *testing.T, stdin string, args ...string) (string, error) {
	t.Helper()
	if testConfigPath == "" {
		useTempConfig(t)
	}
	args = append([]string{"--config", testConfigPath}, args...)
	cmd := NewRootCommand("test", "none", "never")
	var out bytes.Buffer
	cmd.SetIn(strings.NewReader(stdin))
	cmd.SetOut(&out)
	cmd.SetErr(&out)
	cmd.SetArgs(args)
	err := cmd.Execute()
	return out.String(), err
}

func TestLoginAddsClusterAndStoresSession(t *testing.T) {
	srv := newFakeAuthServer(t)
	cfgPath := useTempConfig(t)

	out, err := runRoot(t, "s3cret\n", "login", "--cluster", "lab", "--server", srv.URL, "--user", "admin@example.com", "--password-stdin")
	if err != nil {
		t.Fatalf("login: %v (output %q)", err, out)
	}
	if !strings.Contains(out, "Logged in to lab") || !strings.Contains(out, "role admin") {
		t.Errorf("login output = %q", out)
	}
	if got := srv.body("/api/auth/login"); got["email"] != "admin@example.com" || got["username"] != nil {
		t.Errorf("an identifier with @ must be sent as email only, body = %v", got)
	}

	mgr, err := config.NewManager(cfgPath)
	if err != nil {
		t.Fatal(err)
	}
	cluster, err := mgr.GetCurrentCluster()
	if err != nil || cluster.Name != "lab" || cluster.Server != srv.URL {
		t.Fatalf("current cluster = %+v, %v", cluster, err)
	}
	session, err := auth.NewTokenStoreAt(filepath.Join(filepath.Dir(cfgPath), "tokens.json")).Load("lab")
	if err != nil || session.Token != "access-1" || session.RefreshToken != "refresh-1" {
		t.Fatalf("stored session = %+v, %v", session, err)
	}
	info, err := os.Stat(filepath.Join(filepath.Dir(cfgPath), "tokens.json"))
	if err != nil || info.Mode().Perm() != 0600 {
		t.Errorf("tokens.json mode = %v, %v; want 0600", info.Mode().Perm(), err)
	}

	// whoami sends the stored token.
	out, err = runRoot(t, "", "whoami")
	if err != nil || !strings.Contains(out, "admin@example.com") {
		t.Fatalf("whoami = %q, %v", out, err)
	}
	if len(srv.bearers()) != 1 || srv.bearers()[0] != "Bearer access-1" {
		t.Errorf("whoami bearer = %v", srv.bearers())
	}
}

func TestLoginUsernameAndTwoFactor(t *testing.T) {
	srv := newFakeAuthServer(t)
	srv.requires2FA = true
	useTempConfig(t)

	out, err := runRoot(t, "s3cret", "login", "--server", srv.URL, "-u", "admin", "--password-stdin", "--otp", "123456")
	if err != nil {
		t.Fatalf("login: %v (%q)", err, out)
	}
	if got := srv.body("/api/auth/login"); got["username"] != "admin" || got["email"] != nil {
		t.Errorf("a plain identifier must be sent as username, body = %v", got)
	}
	if got := srv.body("/api/auth/2fa/verify-login"); got["temp_token"] != "temp-1" || got["code"] != "123456" {
		t.Errorf("2FA body = %v", got)
	}
	out, err = runRoot(t, "", "config", "get-clusters")
	if err != nil || !strings.Contains(out, "default") || !strings.Contains(out, "yes") {
		t.Errorf("get-clusters after login = %q, %v", out, err)
	}
}

func TestLoginWrongPasswordFails(t *testing.T) {
	srv := newFakeAuthServer(t)
	useTempConfig(t)

	_, err := runRoot(t, "wrong", "login", "--server", srv.URL, "-u", "admin", "--password-stdin")
	if err == nil || !strings.Contains(err.Error(), "invalid credentials") {
		t.Fatalf("err = %v, want the server's reason", err)
	}
}

// writeSession stores a session for cluster "lab" pointing at server.
func writeSession(t *testing.T, cfgPath, server string, session *auth.Session) {
	t.Helper()
	mgr, err := config.NewManager(cfgPath)
	if err != nil {
		t.Fatal(err)
	}
	if err := mgr.SetCluster(config.Cluster{Name: "lab", Server: server}); err != nil {
		t.Fatal(err)
	}
	if err := auth.NewTokenStoreAt(filepath.Join(filepath.Dir(cfgPath), "tokens.json")).Save("lab", session); err != nil {
		t.Fatal(err)
	}
}

func TestExpiredSessionIsRefreshedAndRotated(t *testing.T) {
	srv := newFakeAuthServer(t)
	cfgPath := useTempConfig(t)
	writeSession(t, cfgPath, srv.URL, &auth.Session{
		Token: "access-old", RefreshToken: "refresh-old", ExpiresAt: time.Now().Add(-time.Minute),
	})

	if out, err := runRoot(t, "", "whoami"); err != nil {
		t.Fatalf("whoami: %v (%q)", err, out)
	}
	if srv.bearers()[0] != "Bearer access-new" {
		t.Errorf("request after refresh used %q", srv.bearers()[0])
	}
	stored, err := auth.NewTokenStoreAt(filepath.Join(filepath.Dir(cfgPath), "tokens.json")).Load("lab")
	if err != nil || stored.RefreshToken != "refresh-new" {
		t.Fatalf("rotated refresh token not saved: %+v, %v", stored, err)
	}

	// The rotated session is used as-is on the next command: no second refresh.
	if _, err := runRoot(t, "", "whoami"); err != nil {
		t.Fatal(err)
	}
	if srv.refreshCount() != 1 {
		t.Errorf("refresh calls = %d, want 1", srv.refreshCount())
	}
}

func TestRevokedRefreshTokenAsksForLogin(t *testing.T) {
	srv := newFakeAuthServer(t)
	cfgPath := useTempConfig(t)
	writeSession(t, cfgPath, srv.URL, &auth.Session{
		Token: "access-old", RefreshToken: "refresh-stolen", ExpiresAt: time.Now().Add(-time.Minute),
	})

	_, err := runRoot(t, "", "vm", "list")
	if err == nil || !strings.Contains(err.Error(), "novacron login") || !strings.Contains(err.Error(), "refresh token revoked") {
		t.Fatalf("err = %v", err)
	}
}

func TestCommandsWithoutConfigExplainSetup(t *testing.T) {
	useTempConfig(t)
	_, err := runRoot(t, "", "vm", "list")
	if err == nil || !strings.Contains(err.Error(), "novacron config set-cluster") {
		t.Fatalf("err = %v", err)
	}
}

func TestLogoutRevokesAndForgets(t *testing.T) {
	srv := newFakeAuthServer(t)
	cfgPath := useTempConfig(t)
	writeSession(t, cfgPath, srv.URL, &auth.Session{Token: "a", RefreshToken: "refresh-1", ExpiresAt: time.Now().Add(time.Hour)})

	out, err := runRoot(t, "", "logout")
	if err != nil || !strings.Contains(out, "Logged out of lab") {
		t.Fatalf("logout = %q, %v", out, err)
	}
	if got := srv.body("/api/auth/logout"); got["refreshToken"] != "refresh-1" {
		t.Errorf("logout body = %v", got)
	}
	if _, err := runRoot(t, "", "whoami"); err == nil || !strings.Contains(err.Error(), "not logged in") {
		t.Errorf("whoami after logout: %v", err)
	}
}
