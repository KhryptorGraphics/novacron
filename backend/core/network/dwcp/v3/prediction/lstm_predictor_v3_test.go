package prediction

import (
	"errors"
	"math"
	"path/filepath"
	"testing"
	"time"

	"github.com/khryptorgraphics/novacron/backend/core/network/dwcp/onnxinfer"
	"github.com/khryptorgraphics/novacron/backend/core/network/dwcp/prediction"
	"github.com/khryptorgraphics/novacron/backend/core/network/dwcp/upgrade"
)

// Fixture stand-ins for the trained models with the same shapes: each returns
// the first four features of the last timestep, so a correct
// normalise/denormalise round trip reproduces the newest sample. Regenerate
// with onnxinfer/testdata/gen_models.py.
var (
	fixtureDatacenterModel = filepath.Join("..", "..", "onnxinfer", "testdata", "last_step_10x6.onnx")
	fixtureInternetModel   = filepath.Join("..", "..", "onnxinfer", "testdata", "last_step_60x5.onnx")
)

// skipWithoutONNX skips when ONNX Runtime is not usable in this process (no
// cgo, or no libonnxruntime 1.22 at onnxinfer.LibraryPath(); set
// NOVACRON_ONNXRUNTIME_LIB).
func skipWithoutONNX(t testing.TB, err error) {
	t.Helper()
	if errors.Is(err, onnxinfer.ErrUnavailable) {
		t.Skipf("ONNX Runtime not usable here (set %s): %v", onnxinfer.LibraryEnv, err)
	}
}

func newFixtureV3(t testing.TB) *LSTMPredictorV3 {
	t.Helper()
	p, err := NewLSTMPredictorV3(fixtureInternetModel)
	skipWithoutONNX(t, err)
	if err != nil {
		t.Fatalf("NewLSTMPredictorV3: %v", err)
	}
	t.Cleanup(p.Close)
	return p
}

// newFixturePBA builds a PBAv3 on both fixture models with mode detection off.
func newFixturePBA(t testing.TB) *PBAv3 {
	t.Helper()
	probe, err := onnxinfer.Load(fixtureInternetModel)
	skipWithoutONNX(t, err)
	if err == nil {
		_ = probe.Close()
	}
	config := DefaultPBAv3Config()
	config.EnableModeDetection = false
	config.DatacenterModelPath = fixtureDatacenterModel
	config.InternetModelPath = fixtureInternetModel
	pba, err := NewPBAv3(config)
	if err != nil {
		t.Fatalf("NewPBAv3: %v", err)
	}
	t.Cleanup(pba.Close)
	if pba.datacenterPredictor == nil || pba.internetPredictor == nil {
		t.Fatal("fixture models did not load")
	}
	return pba
}

// newModelFreePBA builds a PBAv3 whose model paths do not exist, so both
// predictors are absent and predictions use the heuristic fallback.
func newModelFreePBA(t testing.TB) *PBAv3 {
	t.Helper()
	dir := t.TempDir()
	config := DefaultPBAv3Config()
	config.EnableModeDetection = false
	config.DatacenterModelPath = filepath.Join(dir, "absent-dc.onnx")
	config.InternetModelPath = filepath.Join(dir, "absent-inet.onnx")
	pba, err := NewPBAv3(config)
	if err != nil {
		t.Fatalf("NewPBAv3: %v", err)
	}
	t.Cleanup(pba.Close)
	return pba
}

func internetHistory(n int) []prediction.NetworkSample {
	h := make([]prediction.NetworkSample, n)
	for i := range h {
		h[i] = prediction.NetworkSample{
			Timestamp:     time.Now().Add(time.Duration(i-n) * time.Second),
			BandwidthMbps: 50 + float64(i),
			LatencyMs:     80 + float64(i),
			PacketLoss:    0.0005 * float64(i%20),
			JitterMs:      4 + float64(i)/10,
			TimeOfDay:     20,
		}
	}
	return h
}

func TestLSTMPredictorV3RoundTripsNewestSample(t *testing.T) {
	p := newFixtureV3(t)
	history := internetHistory(70)
	last := history[len(history)-1]

	pred, err := p.Predict(history)
	if err != nil {
		t.Fatalf("Predict: %v", err)
	}
	for _, c := range []struct {
		name      string
		got, want float64
	}{
		{"bandwidth", pred.PredictedBandwidthMbps, last.BandwidthMbps},
		{"latency", pred.PredictedLatencyMs, last.LatencyMs},
		{"packet loss", pred.PredictedPacketLoss, last.PacketLoss},
		{"jitter", pred.PredictedJitterMs, last.JitterMs},
	} {
		if math.Abs(c.got-c.want) > 1e-3*math.Max(1, c.want) {
			t.Errorf("%s = %v, want %v (normalisation does not round-trip)", c.name, c.got, c.want)
		}
	}
}

func TestLSTMPredictorV3NeedsSixtySamples(t *testing.T) {
	p := newFixtureV3(t)
	if _, err := p.Predict(internetHistory(59)); err == nil {
		t.Fatal("Predict accepted 59 samples; the internet model needs 60")
	}
}

func TestLSTMPredictorV3ReloadKeepsOldModelOnFailure(t *testing.T) {
	p := newFixtureV3(t)
	if err := p.ReloadModel(filepath.Join(t.TempDir(), "absent.onnx")); err == nil {
		t.Fatal("ReloadModel of a missing file succeeded")
	}
	if _, err := p.Predict(internetHistory(60)); err != nil {
		t.Fatalf("Predict after a failed reload: %v", err)
	}
}

func TestLSTMPredictorV3ParseOutputClamps(t *testing.T) {
	p := &LSTMPredictorV3{outputCount: 4, targetAccuracy: 0.7, minConfidence: 0.4}
	pred, err := p.parseOutput([]float32{-1, -1, 40, -1})
	if err != nil {
		t.Fatalf("parseOutput: %v", err)
	}
	if pred.PredictedBandwidthMbps != 0 || pred.PredictedLatencyMs != 0 ||
		pred.PredictedPacketLoss != 1 || pred.PredictedJitterMs != 0 {
		t.Fatalf("out-of-range output not clamped: %+v", pred)
	}
}

func TestPBAv3FallsBackWithoutModels(t *testing.T) {
	pba := newModelFreePBA(t)
	pba.mu.Lock()
	pba.currentMode = upgrade.ModeDatacenter
	pba.mu.Unlock()
	for range 3 {
		pba.AddSample(prediction.NetworkSample{Timestamp: time.Now(), BandwidthMbps: 300, LatencyMs: 30})
	}
	pred, err := pba.PredictBandwidth(t.Context())
	if err != nil {
		t.Fatalf("PredictBandwidth: %v", err)
	}
	if pred.ModelVersion != "heuristic-fallback" || pred.PredictedBandwidthMbps != 300 {
		t.Fatalf("fallback prediction = %+v, want the 300 Mbps history mean", pred)
	}
}
