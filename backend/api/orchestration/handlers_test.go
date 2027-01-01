package orchestration

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/gorilla/mux"
	"github.com/khryptorgraphics/novacron/backend/core/orchestration/autoscaling"
	"github.com/khryptorgraphics/novacron/backend/core/orchestration/events"
	"github.com/khryptorgraphics/novacron/backend/core/orchestration/placement"
	"github.com/khryptorgraphics/novacron/backend/core/orchestration/policy"
	"github.com/sirupsen/logrus"
)

// newPlacementRouter serves the orchestration routes with the real placement
// engine over one node; the placement handlers use no other component.
func newPlacementRouter() *mux.Router {
	logger := logrus.New()
	logger.SetOutput(io.Discard)
	engine := placement.NewDefaultPlacementEngine(logger)
	engine.SetNodeSource(func(context.Context) ([]*placement.Node, error) {
		capacity := placement.NodeCapacity{CPU: 16, Memory: 32768, Storage: 1000}
		return []*placement.Node{{ID: "node-a", Capacity: capacity, Available: capacity, State: placement.NodeStateReady, Health: 1}}, nil
	})
	api := NewOrchestrationAPI(logger, nil, nil, nil, nil, engine)
	router := mux.NewRouter()
	api.RegisterRoutes(router)
	return router
}

func serve(router *mux.Router, method, path, body string) *httptest.ResponseRecorder {
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, httptest.NewRequest(method, path, strings.NewReader(body)))
	return rec
}

// place posts a placement request, optionally with a caller-chosen request_id,
// and returns the response.
func place(router *mux.Router, requestID string) *httptest.ResponseRecorder {
	id := ""
	if requestID != "" {
		id = fmt.Sprintf(`"request_id":%q,`, requestID)
	}
	return serve(router, http.MethodPost, "/orchestration/placement",
		`{`+id+`"vm_id":"vm-9","vm_spec":{"cpu_cores":2,"memory_mb":2048,"storage_gb":20},"strategy":"balanced"}`)
}

func decodeDecision(t *testing.T, rec *httptest.ResponseRecorder) placement.PlacementDecision {
	t.Helper()
	if rec.Code != http.StatusOK {
		t.Fatalf("status %d: %s", rec.Code, rec.Body.String())
	}
	var decision placement.PlacementDecision
	if err := json.Unmarshal(rec.Body.Bytes(), &decision); err != nil {
		t.Fatalf("decode %s: %v", rec.Body.String(), err)
	}
	return decision
}

func TestPlacementDecisionIsReturnedByItsRequestID(t *testing.T) {
	router := newPlacementRouter()

	for name, requestID := range map[string]string{"server assigned": "", "caller chosen": "deploy:web.1_a-b"} {
		t.Run(name, func(t *testing.T) {
			posted := place(router, requestID)
			decision := decodeDecision(t, posted)
			if decision.RequestID == "" || requestID != "" && decision.RequestID != requestID {
				t.Fatalf("request_id = %q, sent %q", decision.RequestID, requestID)
			}
			if decision.VMID != "vm-9" || decision.SelectedNode == "" {
				t.Fatalf("not a decision for vm-9: %s", posted.Body.String())
			}

			got := serve(router, http.MethodGet, "/orchestration/placement/"+decision.RequestID, "")
			if got.Code != http.StatusOK || got.Body.String() != posted.Body.String() {
				t.Fatalf("lookup answered %d %s, POST answered %s", got.Code, got.Body.String(), posted.Body.String())
			}
		})
	}

	first, second := decodeDecision(t, place(router, "")), decodeDecision(t, place(router, ""))
	if first.RequestID == second.RequestID {
		t.Fatalf("two requests share the assigned id %q", first.RequestID)
	}
}

func TestPlacementDecisionUnknownIDIsNotFound(t *testing.T) {
	rec := serve(newPlacementRouter(), http.MethodGet, "/orchestration/placement/placement-404", "")
	if rec.Code != http.StatusNotFound || !strings.Contains(rec.Body.String(), "Placement decision not found") {
		t.Fatalf("unknown id answered %d %s", rec.Code, rec.Body.String())
	}
}

func TestPlacementRejectsAnUnusableRequestID(t *testing.T) {
	router := newPlacementRouter()
	for _, id := range []string{"a/b", "..", "has space", strings.Repeat("x", 129)} {
		if rec := place(router, id); rec.Code != http.StatusBadRequest {
			t.Errorf("request_id %q answered %d %s", id, rec.Code, rec.Body.String())
		}
	}
	if rec := place(router, strings.Repeat("x", 128)); rec.Code != http.StatusOK {
		t.Errorf("a 128 character request_id answered %d %s", rec.Code, rec.Body.String())
	}
}

func TestValidateAnswersAnInvalidPolicyWithItsErrors(t *testing.T) {
	logger := logrus.New()
	logger.SetOutput(io.Discard)
	api := NewOrchestrationAPI(logger, nil, nil, nil, policy.NewDefaultPolicyEngine(logger, events.NewNoopEventBus()), nil)
	router := mux.NewRouter()
	api.RegisterRoutes(router)

	rec := serve(router, http.MethodPost, "/orchestration/policies/new/validate", `{"name":""}`)
	var result policy.PolicyValidationResult
	if rec.Code != http.StatusOK || json.Unmarshal(rec.Body.Bytes(), &result) != nil {
		t.Fatalf("invalid policy answered %d %s", rec.Code, rec.Body.String())
	}
	if result.Valid || len(result.Errors) == 0 || result.Errors[0].Field != "name" {
		t.Fatalf("result %s", rec.Body.String())
	}
	if rec := serve(router, http.MethodPost, "/orchestration/policies/new/validate", `[]`); rec.Code != http.StatusBadRequest {
		t.Fatalf("a body that is no policy document answered %d", rec.Code)
	}
}

func TestRejectedInputAnswers400AndChangesNothing(t *testing.T) {
	logger := logrus.New()
	logger.SetOutput(io.Discard)
	api := NewOrchestrationAPI(logger, nil, autoscaling.NewDefaultAutoScaler(logger, nil), nil,
		policy.NewDefaultPolicyEngine(logger, nil), placement.NewDefaultPlacementEngine(logger))
	router := mux.NewRouter()
	api.RegisterRoutes(router)

	const targets = "/orchestration/autoscaling/targets"
	if rec := serve(router, http.MethodPost, targets, `{"id":"web","type":"vm","enabled":true}`); rec.Code != http.StatusCreated {
		t.Fatalf("create answered %d %s", rec.Code, rec.Body.String())
	}

	percentages := `"thresholds":{"cpu_scale_up_threshold":80,"cpu_scale_down_threshold":20,` +
		`"memory_scale_up_threshold":85,"memory_scale_down_threshold":30,"min_replicas":1,"max_replicas":10}`
	for name, request := range map[string]struct{ method, path, body string }{
		"target create": {http.MethodPost, targets, `{"id":"db",` + percentages + `}`},
		"target update": {http.MethodPut, targets + "/web", `{"type":"vm",` + percentages + `}`},
		"policy": {http.MethodPost, "/orchestration/policies",
			`{"name":"p","rules":[{"name":"r","conditions":[{"cel_expression":"metrics.cpu >"}]}]}`},
		"placement": {http.MethodPost, "/orchestration/placement", `{"vm_id":"vm-9","strategy":"cost_optimized"}`},
	} {
		if rec := serve(router, request.method, request.path, request.body); rec.Code != http.StatusBadRequest {
			t.Errorf("%s answered %d %s", name, rec.Code, rec.Body.String())
		}
	}

	// The rejected update kept the target and the rejected create added none.
	listed := serve(router, http.MethodGet, targets, "").Body.String()
	if !strings.Contains(listed, `"id":"web"`) || !strings.Contains(listed, `"count":1`) {
		t.Errorf("targets after the rejected requests: %s", listed)
	}
	if rec := serve(router, http.MethodPut, targets+"/ghost", `{"type":"vm"}`); rec.Code != http.StatusNotFound {
		t.Errorf("update of an unknown target answered %d %s", rec.Code, rec.Body.String())
	}
	if rec := serve(router, http.MethodGet, targets+"/ghost/decision", ""); rec.Code != http.StatusNotFound {
		t.Errorf("decision for an unknown target answered %d %s", rec.Code, rec.Body.String())
	}
}

func TestUnknownPolicyIDIsNotFound(t *testing.T) {
	logger := logrus.New()
	logger.SetOutput(io.Discard)
	api := NewOrchestrationAPI(logger, nil, nil, nil, policy.NewDefaultPolicyEngine(logger, nil), nil)
	router := mux.NewRouter()
	api.RegisterRoutes(router)

	for name, request := range map[string]struct{ method, path, body string }{
		"update":   {http.MethodPut, "/orchestration/policies/ghost", `{"name":"p"}`},
		"evaluate": {http.MethodPost, "/orchestration/policies/ghost/evaluate", `{}`},
		"get":      {http.MethodGet, "/orchestration/policies/ghost", ""},
		"delete":   {http.MethodDelete, "/orchestration/policies/ghost", ""},
	} {
		if rec := serve(router, request.method, request.path, request.body); rec.Code != http.StatusNotFound {
			t.Errorf("%s of an unknown policy answered %d %s", name, rec.Code, rec.Body.String())
		}
	}
}

func TestPlacementStoreDropsTheOldestDecision(t *testing.T) {
	router := newPlacementRouter()
	lookup := func(id string) int {
		return serve(router, http.MethodGet, "/orchestration/placement/"+id, "").Code
	}
	for i := range maxStoredPlacements {
		decodeDecision(t, place(router, fmt.Sprintf("r-%d", i)))
	}

	// Repeating a stored id replaces its decision without using a second slot.
	decodeDecision(t, place(router, "r-5"))
	if code := lookup("r-0"); code != http.StatusOK {
		t.Fatalf("oldest decision of a full store answered %d", code)
	}

	decodeDecision(t, place(router, "one-too-many"))
	for id, want := range map[string]int{
		"r-0":          http.StatusNotFound,
		"r-1":          http.StatusOK,
		"one-too-many": http.StatusOK,
	} {
		if code := lookup(id); code != want {
			t.Errorf("lookup of %s answered %d, want %d", id, code, want)
		}
	}
}
