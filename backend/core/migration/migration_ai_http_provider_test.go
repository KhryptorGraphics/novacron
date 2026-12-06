package migration

import (
	"errors"
	"net/http"
	"net/http/httptest"
	"sync/atomic"
	"testing"
	"time"
)

// The ai-engine serves no migration model: every HTTPMigrationAIProvider call
// must fail with ErrMigrationAICapabilityUnsupported and never reach the wire
// (the old code POSTed to unserved paths, retried with backoff, and panicked on
// unchecked type assertions when a 200 lacked the expected keys).
func TestHTTPMigrationAIProviderUnsupportedMakesNoCall(t *testing.T) {
	var calls int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		atomic.AddInt32(&calls, 1)
		_, _ = w.Write([]byte(`{}`)) // a 200 without any expected key
	}))
	defer srv.Close()

	p := NewHTTPMigrationAIProvider(srv.URL, time.Second, 3)
	var errs []error
	collect := func(err error) { errs = append(errs, err) }

	_, _, err := p.PredictMigrationTime("a", "b", "small")
	collect(err)
	_, err = p.PredictBandwidthRequirements("small", "good")
	collect(err)
	_, err = p.PredictOptimalPath("a", "b", nil)
	collect(err)
	_, err = p.OptimizeMigrationStrategy(nil, nil)
	collect(err)
	_, err = p.OptimizeCompressionSettings(nil)
	collect(err)
	_, err = p.OptimizeMemoryIterations(nil)
	collect(err)
	_, err = p.AnalyzeNetworkConditions("n")
	collect(err)
	_, err = p.DetectAnomalies(map[string]interface{}{"progress": 0.5})
	collect(err)
	_, err = p.RecommendDynamicAdjustments("m", nil)
	collect(err)
	_, err = p.AnalyzeMigrationPatterns(nil)
	collect(err)
	_, err = p.PredictFailureRisk(nil)
	collect(err)

	if len(errs) != 11 {
		t.Fatalf("collected %d results", len(errs))
	}
	for i, err := range errs {
		if !errors.Is(err, ErrMigrationAICapabilityUnsupported) {
			t.Fatalf("call %d: err = %v", i, err)
		}
	}
	if n := atomic.LoadInt32(&calls); n != 0 {
		t.Fatalf("provider made %d HTTP calls", n)
	}
}

func TestSafeMigrationAIProviderFallsBackFromUnsupported(t *testing.T) {
	safe := NewSafeMigrationAIProvider(NewHTTPMigrationAIProvider("http://127.0.0.1:1", time.Second, 3), MigrationConfig{})
	start := time.Now()
	d, conf, err := safe.PredictMigrationTime("a", "b", "small")
	if err != nil || d <= 0 || conf <= 0 {
		t.Fatalf("fallback = %v %v %v", d, conf, err)
	}
	if el := time.Since(start); el > time.Second {
		t.Fatalf("fallback took %v", el)
	}
}
