package scheduler

import (
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

type recordedAIRequest struct {
	Method, Path, Query, APIKey string
	Body                        map[string]interface{}
}

// fakeAIEngine records every request and answers with reply.
func fakeAIEngine(t *testing.T, reply func(w http.ResponseWriter, r *http.Request)) (*httptest.Server, func() []recordedAIRequest, *int32) {
	t.Helper()
	var (
		mu    sync.Mutex
		reqs  []recordedAIRequest
		count int32
	)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		atomic.AddInt32(&count, 1)
		raw, _ := io.ReadAll(r.Body)
		rec := recordedAIRequest{Method: r.Method, Path: r.URL.Path, Query: r.URL.RawQuery, APIKey: r.Header.Get("X-API-Key")}
		_ = json.Unmarshal(raw, &rec.Body)
		mu.Lock()
		reqs = append(reqs, rec)
		mu.Unlock()
		reply(w, r)
	}))
	t.Cleanup(srv.Close)
	return srv, func() []recordedAIRequest {
		mu.Lock()
		defer mu.Unlock()
		return append([]recordedAIRequest(nil), reqs...)
	}, &count
}

func noBackoffProvider(url string, retries int) *HTTPAIProvider {
	p := NewHTTPAIProvider(url, 2*time.Second, retries)
	p.backoff = func(int) time.Duration { return 0 }
	return p
}

func TestHTTPAIProviderDetectAnomaliesContract(t *testing.T) {
	srv, reqs, _ := fakeAIEngine(t, func(w http.ResponseWriter, r *http.Request) {
		_, _ = io.WriteString(w, `{"request_id":"x","model_id":"m","prediction":1,"confidence":0.9,
			"probabilities":{"normal":0.1,"anomaly":0.9},"response_time":0.01,"timestamp":"t",
			"metadata":{"anomaly_score":0.83,"anomaly_types":["cpu_spike","memory_leak"],"severity":"high","threshold":0.5}}`)
	})
	p := noBackoffProvider(srv.URL+"/", 0)
	p.SetAPIKey("k-123")

	isAnom, score, types, err := p.DetectAnomalies(map[string]float64{"cpu_utilization": 0.97})
	if err != nil {
		t.Fatalf("DetectAnomalies: %v", err)
	}
	if !isAnom || score != 0.83 || len(types) != 2 || types[0] != "cpu_spike" {
		t.Fatalf("mapped result = %v %v %v", isAnom, score, types)
	}
	got := reqs()[0]
	if got.Method != http.MethodPost || got.Path != "/api/v1/anomaly/detect" || got.APIKey != "k-123" {
		t.Fatalf("request = %+v", got)
	}
	if id, _ := got.Body["request_id"].(string); !strings.HasPrefix(id, "sched-") {
		t.Fatalf("request_id = %v", got.Body["request_id"])
	}
	feats, _ := got.Body["features"].(map[string]interface{})
	if feats["cpu_utilization"] != 0.97 {
		t.Fatalf("features = %v", got.Body["features"])
	}
}

func TestHTTPAIProviderDetectAnomaliesNormal(t *testing.T) {
	srv, _, _ := fakeAIEngine(t, func(w http.ResponseWriter, r *http.Request) {
		_, _ = io.WriteString(w, `{"prediction":0,"metadata":{"anomaly_score":0.1,"anomaly_types":[]}}`)
	})
	isAnom, score, _, err := noBackoffProvider(srv.URL, 0).DetectAnomalies(map[string]float64{"cpu_utilization": 0.2})
	if err != nil || isAnom || score != 0.1 {
		t.Fatalf("got %v %v %v", isAnom, score, err)
	}
}

func TestHTTPAIProviderScalingContract(t *testing.T) {
	srv, reqs, _ := fakeAIEngine(t, func(w http.ResponseWriter, r *http.Request) {
		_, _ = io.WriteString(w, `{"recommendation":{"action":"scale_up","target_resources":{"cpu_cores":4},"confidence":0.8,"priority":2},"workload_id":"vm-1","objective":"balanced"}`)
	})
	p := noBackoffProvider(srv.URL, 0)

	recs, err := p.GetScalingRecommendations("vm-1", map[string]float64{"cpu_usage": 0.91, "memory_utilization": 0.4, "cpu_cores": 2}, nil)
	if err != nil {
		t.Fatalf("GetScalingRecommendations: %v", err)
	}
	if len(recs) != 1 || recs[0]["action"] != "scale_up" {
		t.Fatalf("recs = %v", recs)
	}
	got := reqs()[0]
	if got.Path != "/api/v1/resource/optimize-single" || got.Query != "objective=balanced" {
		t.Fatalf("request = %+v", got)
	}
	want := map[string]interface{}{"workload_id": "vm-1", "workload_type": "general", "cpu_utilization": 0.91, "memory_utilization": 0.4, "cpu_cores": 2.0}
	if len(got.Body) != len(want) {
		t.Fatalf("body = %v, want %v", got.Body, want)
	}
	for k, v := range want {
		if got.Body[k] != v {
			t.Fatalf("body[%s] = %v, want %v (body %v)", k, got.Body[k], v, got.Body)
		}
	}
	if got.APIKey != "" {
		t.Fatalf("X-API-Key sent without a configured key: %q", got.APIKey)
	}
}

func TestHTTPAIProviderScalingNoRecommendation(t *testing.T) {
	srv, _, _ := fakeAIEngine(t, func(w http.ResponseWriter, r *http.Request) {
		_, _ = io.WriteString(w, `{"recommendation":null,"message":"No optimization needed","workload_id":"vm-1","objective":"balanced"}`)
	})
	recs, err := noBackoffProvider(srv.URL, 0).GetScalingRecommendations("vm-1", nil, nil)
	if err != nil || recs == nil || len(recs) != 0 {
		t.Fatalf("recs = %#v, err = %v", recs, err)
	}
}

func TestHTTPAIProviderNoModelIsNotRetried(t *testing.T) {
	srv, _, count := fakeAIEngine(t, func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusServiceUnavailable)
		_, _ = io.WriteString(w, `{"detail":"no trained anomaly model is loaded"}`)
	})
	_, _, _, err := noBackoffProvider(srv.URL, 3).DetectAnomalies(map[string]float64{"cpu_utilization": 1})
	if err == nil || !strings.Contains(err.Error(), "no trained anomaly model") {
		t.Fatalf("err = %v", err)
	}
	if n := atomic.LoadInt32(count); n != 1 {
		t.Fatalf("503 was retried: %d requests", n)
	}
}

func TestHTTPAIProviderClientErrorNotRetried(t *testing.T) {
	srv, _, count := fakeAIEngine(t, func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusUnauthorized)
	})
	if _, _, _, err := noBackoffProvider(srv.URL, 3).DetectAnomalies(nil); err == nil {
		t.Fatal("401 returned no error")
	}
	if n := atomic.LoadInt32(count); n != 1 {
		t.Fatalf("401 was retried: %d requests", n)
	}
}

func TestHTTPAIProviderServerErrorRetriedThenSucceeds(t *testing.T) {
	var n int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if atomic.AddInt32(&n, 1) < 3 {
			w.WriteHeader(http.StatusInternalServerError)
			return
		}
		_, _ = io.WriteString(w, `{"prediction":0,"metadata":{"anomaly_score":0.05}}`)
	}))
	defer srv.Close()

	_, score, _, err := noBackoffProvider(srv.URL, 2).DetectAnomalies(nil)
	if err != nil || score != 0.05 {
		t.Fatalf("score=%v err=%v", score, err)
	}
	if got := atomic.LoadInt32(&n); got != 3 {
		t.Fatalf("requests = %d, want 3", got)
	}
}

func TestHTTPAIProviderUnsupportedCapabilitiesMakeNoCall(t *testing.T) {
	srv, _, count := fakeAIEngine(t, func(w http.ResponseWriter, r *http.Request) {})
	p := noBackoffProvider(srv.URL, 3)
	errs := []error{}
	_, _, err := p.PredictResourceDemand("n1", ResourceCPU, 60)
	errs = append(errs, err)
	_, err = p.OptimizePerformance(nil, nil)
	errs = append(errs, err)
	_, err = p.AnalyzeWorkload("vm", nil)
	errs = append(errs, err)
	_, err = p.OptimizeMigration("vm", "a", []string{"b"}, nil)
	errs = append(errs, err)
	_, err = p.OptimizeBandwidth("net", nil, nil)
	errs = append(errs, err)
	for i, err := range errs {
		if !errors.Is(err, ErrAICapabilityUnsupported) {
			t.Fatalf("call %d: err = %v, want ErrAICapabilityUnsupported", i, err)
		}
	}
	if n := atomic.LoadInt32(count); n != 0 {
		t.Fatalf("unsupported capabilities made %d HTTP calls", n)
	}
}

// The scheduler wiring must fall back immediately (no retry backoff) when the
// engine has no model for a capability.
func TestSafeAIProviderFallsBackOnUnsupportedWithoutDelay(t *testing.T) {
	srv, _, count := fakeAIEngine(t, func(w http.ResponseWriter, r *http.Request) {})
	safe := NewSafeAIProvider(NewHTTPAIProvider(srv.URL, 2*time.Second, 3), DefaultSchedulerConfig())
	start := time.Now()
	preds, _, err := safe.PredictResourceDemand("n1", ResourceCPU, 60)
	if err != nil || len(preds) == 0 {
		t.Fatalf("fallback preds=%v err=%v", preds, err)
	}
	if d := time.Since(start); d > time.Second {
		t.Fatalf("fallback took %v", d)
	}
	if n := atomic.LoadInt32(count); n != 0 {
		t.Fatalf("HTTP calls = %d", n)
	}
}
