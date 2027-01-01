package main

// Route inventory: the live router table is the contract. This test walks
// every route the canonical server registers and checks it against the
// machine-checked tables of docs/CANONICAL_CONTRACT_MATRIX.md and the paths of
// backend/api/openapi.yaml, in both directions, and probes each route's real
// access level. Adding a route without a matrix row (or documenting one that
// does not exist, or with the wrong access) fails here.

import (
	"bufio"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"regexp"
	"runtime"
	"sort"
	"strings"
	"testing"
	"time"

	"github.com/DATA-DOG/go-sqlmock"
	"github.com/gorilla/mux"
	"github.com/khryptorgraphics/novacron/backend/core/auth"
	"github.com/khryptorgraphics/novacron/backend/pkg/config"
	"gopkg.in/yaml.v2"
)

// liveRoute is one registered method+path template with the status codes it
// answered to an unauthenticated request, a viewer token and an operator token.
type liveRoute struct {
	Method, Path             string
	Unauth, Viewer, Operator int
}

func (r liveRoute) key() string { return r.Method + " " + r.Path }

// repoFile resolves a path relative to the repository root from this file.
func repoFile(t *testing.T, rel string) string {
	t.Helper()
	_, here, _, ok := runtime.Caller(0)
	if !ok {
		t.Fatal("runtime.Caller failed")
	}
	return filepath.Join(filepath.Dir(here), "..", "..", "..", rel)
}

// walkLiveRoutes builds the canonical router exactly as main does and probes
// every route. The database answers only the token lookup (an active user with
// a live session), so authentication and role gates behave as in production
// while every other query fails: handlers that reach the database answer an
// error, which is enough to tell "refused by a gate" from "let through".
func walkLiveRoutes(t *testing.T) []liveRoute {
	t.Helper()
	t.Setenv("NOVACRON_MIGRATION_SECRET", "route-inventory-secret-0123456789abcdef")
	db, mock, err := sqlmock.New(sqlmock.QueryMatcherOption(sqlmock.QueryMatcherFunc(func(expected, actual string) error {
		if strings.TrimSpace(actual) == strings.TrimSpace(sqlAuthenticateTokenLookup) {
			return nil
		}
		return fmt.Errorf("route inventory: no database")
	})))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { db.Close() })
	mock.MatchExpectationsInOrder(false)
	for range 4000 {
		mock.ExpectQuery("token lookup").WillReturnRows(
			sqlmock.NewRows([]string{"updated_at", "status", "id"}).
				AddRow(time.Unix(0, 0), "active", "22222222-2222-2222-2222-222222222222"))
	}

	cfg := &config.Config{}
	cfg.VM.StoragePath = t.TempDir()
	cfg.Server.APIPort = "0"
	// Self-registration is off by default (403); the inventory documents the
	// route as public, which it is once an operator enables it.
	cfg.Auth.AllowRegistration = true
	t.Cleanup(func() { selfRegistration.Store(false) })
	am := auth.NewSimpleAuthManager("route-inventory-jwt-secret", db)
	services, err := initializeCanonicalServices(cfg, db, am, nil)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(services.shutdown)
	router := buildCanonicalRouter(cfg, db, am, services, newStubVMManager(t))

	token := func(role string) string {
		tk, err := issueSessionToken(am.GetJWTSecret(), &auth.User{
			ID: "11111111-1111-1111-1111-111111111111", Username: role, RoleIDs: []string{role}, TenantID: "default",
		}, "22222222-2222-2222-2222-222222222222")
		if err != nil {
			t.Fatal(err)
		}
		return tk
	}
	viewer, operator := token("viewer"), token("operator")
	varPattern := regexp.MustCompile(`\{[^}]+\}`)

	var out []liveRoute
	err = router.Walk(func(route *mux.Route, _ *mux.Router, _ []*mux.Route) error {
		tpl, err := route.GetPathTemplate()
		if err != nil || route.GetHandler() == nil {
			return nil
		}
		methods, _ := route.GetMethods()
		if len(methods) == 0 {
			t.Errorf("route %s has no method constraint: every route must declare its methods", tpl)
			return nil
		}
		concrete := varPattern.ReplaceAllString(tpl, "33333333-3333-3333-3333-333333333333")
		for _, m := range methods {
			probe := func(tok string) int {
				req := httptest.NewRequest(m, concrete, strings.NewReader("{}"))
				req.Header.Set("Content-Type", "application/json")
				if tok != "" {
					req.Header.Set("Authorization", "Bearer "+tok)
				}
				rec := httptest.NewRecorder()
				router.ServeHTTP(rec, req)
				return rec.Code
			}
			out = append(out, liveRoute{Method: m, Path: tpl, Unauth: probe(""), Viewer: probe(viewer), Operator: probe(operator)})
		}
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}
	sort.Slice(out, func(i, j int) bool {
		if out[i].Path != out[j].Path {
			return out[i].Path < out[j].Path
		}
		return out[i].Method < out[j].Method
	})
	return out
}

// documentedRoute is one row of a machine-checked matrix table.
type documentedRoute struct {
	Method, Path, Access, Status string
	Line                         int
}

var (
	matrixHeader = regexp.MustCompile(`^\|\s*Method\s*\|\s*Path\s*\|\s*Access\s*\|\s*Status\s*\|`)
	matrixRow    = regexp.MustCompile("^\\|\\s*`([A-Z]+)`\\s*\\|\\s*`([^`]+)`\\s*\\|\\s*([a-z-]+)\\s*\\|\\s*([a-z]+)\\s*\\|")
)

// readMatrixRoutes parses every table whose header starts with
// "| Method | Path | Access | Status |"; each data row names exactly one
// method and one gorilla/mux path template.
func readMatrixRoutes(t *testing.T) []documentedRoute {
	t.Helper()
	f, err := os.Open(repoFile(t, "docs/CANONICAL_CONTRACT_MATRIX.md"))
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	var rows []documentedRoute
	inTable := false
	sc := bufio.NewScanner(f)
	for n := 1; sc.Scan(); n++ {
		line := strings.TrimSpace(sc.Text())
		switch {
		case matrixHeader.MatchString(line):
			inTable = true
		case !strings.HasPrefix(line, "|"):
			inTable = false
		case inTable && strings.HasPrefix(line, "| ---"):
		case inTable:
			m := matrixRow.FindStringSubmatch(line)
			if m == nil {
				t.Errorf("CANONICAL_CONTRACT_MATRIX.md:%d: route row is not \"| `METHOD` | `path` | access | status | notes |\": %s", n, line)
				continue
			}
			rows = append(rows, documentedRoute{Method: m[1], Path: m[2], Access: m[3], Status: m[4], Line: n})
		}
	}
	if err := sc.Err(); err != nil {
		t.Fatal(err)
	}
	return rows
}

// readOpenAPIOperations returns "METHOD path" for every operation in
// openapi.yaml; the single server URL is the API origin, so paths are full.
func readOpenAPIOperations(t *testing.T) map[string]bool {
	t.Helper()
	raw, err := os.ReadFile(repoFile(t, "backend/api/openapi.yaml"))
	if err != nil {
		t.Fatal(err)
	}
	var doc struct {
		Servers []struct {
			URL string `yaml:"url"`
		} `yaml:"servers"`
		Paths map[string]map[string]interface{} `yaml:"paths"`
	}
	if err := yaml.Unmarshal(raw, &doc); err != nil {
		t.Fatalf("openapi.yaml: %v", err)
	}
	for _, s := range doc.Servers {
		if strings.Contains(strings.TrimPrefix(strings.TrimPrefix(s.URL, "https://"), "http://"), "/") {
			t.Errorf("openapi.yaml server %q carries a path prefix; paths must be full request paths", s.URL)
		}
	}
	ops := map[string]bool{}
	for path, item := range doc.Paths {
		for method := range item {
			switch strings.ToLower(method) {
			case "get", "put", "post", "delete", "patch", "head", "options":
				ops[strings.ToUpper(method)+" "+path] = true
			}
		}
	}
	return ops
}

var validAccess = map[string]bool{"public": true, "user": true, "operator": true, "admin": true, "node": true, "signed": true}

// accessMismatch reports why a route's probed behaviour contradicts its
// documented access level ("" when consistent).
func accessMismatch(r liveRoute, access string) string {
	refused := func(code int) bool { return code == http.StatusUnauthorized || code == http.StatusForbidden }
	switch access {
	case "public":
		if r.Unauth == http.StatusForbidden {
			return fmt.Sprintf("documented public but an anonymous request got %d", r.Unauth)
		}
	case "user":
		if r.Unauth != http.StatusUnauthorized {
			return fmt.Sprintf("documented user but an anonymous request got %d (want 401)", r.Unauth)
		}
		if r.Viewer == http.StatusForbidden || r.Viewer == http.StatusUnauthorized && r.Operator != http.StatusUnauthorized {
			return fmt.Sprintf("documented user but a viewer got %d", r.Viewer)
		}
	case "operator":
		if r.Unauth != http.StatusUnauthorized || r.Viewer != http.StatusForbidden || r.Operator == http.StatusForbidden {
			return fmt.Sprintf("documented operator but anonymous/viewer/operator got %d/%d/%d (want 401/403/not 403)", r.Unauth, r.Viewer, r.Operator)
		}
	case "admin":
		if r.Unauth != http.StatusUnauthorized || r.Viewer != http.StatusForbidden || r.Operator != http.StatusForbidden {
			return fmt.Sprintf("documented admin but anonymous/viewer/operator got %d/%d/%d (want 401/403/403)", r.Unauth, r.Viewer, r.Operator)
		}
	case "node":
		if !strings.HasPrefix(r.Path, "/internal/") || !refused(r.Unauth) || !refused(r.Viewer) {
			return fmt.Sprintf("documented node but anonymous/viewer got %d/%d on %s (want 401|403 under /internal/)", r.Unauth, r.Viewer, r.Path)
		}
	case "signed":
		if r.Unauth/100 == 2 {
			return fmt.Sprintf("documented signed but an unsigned request got %d", r.Unauth)
		}
	}
	return ""
}

// TestRouteInventoryMatchesContract is the route walk: every registered route
// has exactly one live/compat matrix row with its real access level, every
// live/compat row is registered, deferred rows are not, and openapi.yaml
// documents exactly the live routes.
func TestRouteInventoryMatchesContract(t *testing.T) {
	live := walkLiveRoutes(t)
	if len(live) < 100 {
		t.Fatalf("walked only %d routes; the router was not built", len(live))
	}
	liveByKey := map[string]liveRoute{}
	for _, r := range live {
		liveByKey[r.key()] = r
	}

	docs := readMatrixRoutes(t)
	docByKey := map[string]documentedRoute{}
	for _, d := range docs {
		k := d.Method + " " + d.Path
		if prev, dup := docByKey[k]; dup {
			t.Errorf("CANONICAL_CONTRACT_MATRIX.md:%d duplicates line %d: %s", d.Line, prev.Line, k)
		}
		docByKey[k] = d
		if !validAccess[d.Access] {
			t.Errorf("CANONICAL_CONTRACT_MATRIX.md:%d: access %q is not one of public|user|operator|admin|node|signed", d.Line, d.Access)
		}
		_, registered := liveByKey[k]
		switch d.Status {
		case "live", "compat", "unsupported":
			if !registered {
				t.Errorf("CANONICAL_CONTRACT_MATRIX.md:%d documents %s as %s but the server does not register it", d.Line, k, d.Status)
			}
		case "deferred", "retired":
			if registered {
				t.Errorf("CANONICAL_CONTRACT_MATRIX.md:%d marks %s %s but the server registers it", d.Line, k, d.Status)
			}
		default:
			t.Errorf("CANONICAL_CONTRACT_MATRIX.md:%d: status %q is not live|compat|unsupported|deferred|retired", d.Line, d.Status)
		}
	}

	var missing []string
	for _, r := range live {
		d, ok := docByKey[r.key()]
		if !ok {
			missing = append(missing, fmt.Sprintf("| `%s` | `%s` | ? | live | (probe: anon %d, viewer %d, operator %d) |", r.Method, r.Path, r.Unauth, r.Viewer, r.Operator))
			continue
		}
		if why := accessMismatch(r, d.Access); why != "" {
			t.Errorf("CANONICAL_CONTRACT_MATRIX.md:%d %s: %s", d.Line, r.key(), why)
		}
	}
	if len(missing) > 0 {
		t.Errorf("%d registered route(s) have no matrix row; add them to docs/CANONICAL_CONTRACT_MATRIX.md:\n%s", len(missing), strings.Join(missing, "\n"))
	}

	ops := readOpenAPIOperations(t)
	var notInSpec, phantom []string
	for _, d := range docs {
		k := d.Method + " " + d.Path
		if d.Status == "live" && !ops[k] {
			notInSpec = append(notInSpec, k)
		}
	}
	for k := range ops {
		d, ok := docByKey[k]
		if !ok || d.Status != "live" {
			phantom = append(phantom, k)
		}
	}
	sort.Strings(notInSpec)
	sort.Strings(phantom)
	if len(notInSpec) > 0 {
		t.Errorf("openapi.yaml lacks %d live route(s):\n%s", len(notInSpec), strings.Join(notInSpec, "\n"))
	}
	if len(phantom) > 0 {
		t.Errorf("openapi.yaml documents %d operation(s) that are not live routes:\n%s", len(phantom), strings.Join(phantom, "\n"))
	}

	if os.Getenv("NOVACRON_ROUTE_DUMP") != "" {
		for _, r := range live {
			t.Logf("ROUTE %-7s %-64s anon=%d viewer=%d operator=%d", r.Method, r.Path, r.Unauth, r.Viewer, r.Operator)
		}
	}
}

// TestAccessMismatchRules pins the probe interpretation the inventory relies
// on, so a loosened rule cannot silently accept an ungated route.
func TestAccessMismatchRules(t *testing.T) {
	for _, c := range []struct {
		r      liveRoute
		access string
		ok     bool
	}{
		{liveRoute{Path: "/api/x", Unauth: 401, Viewer: 200, Operator: 200}, "user", true},
		{liveRoute{Path: "/api/x", Unauth: 200, Viewer: 200, Operator: 200}, "user", false},
		{liveRoute{Path: "/api/x", Unauth: 401, Viewer: 403, Operator: 500}, "operator", true},
		{liveRoute{Path: "/api/x", Unauth: 401, Viewer: 404, Operator: 404}, "operator", false},
		{liveRoute{Path: "/api/x", Unauth: 401, Viewer: 403, Operator: 403}, "admin", true},
		{liveRoute{Path: "/api/x", Unauth: 401, Viewer: 403, Operator: 200}, "admin", false},
		{liveRoute{Path: "/internal/x", Unauth: 403, Viewer: 403}, "node", true},
		{liveRoute{Path: "/internal/x", Unauth: 200, Viewer: 200}, "node", false},
		{liveRoute{Path: "/api/x", Unauth: 403, Viewer: 403}, "node", false},
		{liveRoute{Path: "/internal/j", Unauth: 400}, "signed", true},
		{liveRoute{Path: "/internal/j", Unauth: 200}, "signed", false},
	} {
		if got := accessMismatch(c.r, c.access) == ""; got != c.ok {
			t.Errorf("accessMismatch(%+v, %s) ok=%v, want %v", c.r, c.access, got, c.ok)
		}
	}
}
