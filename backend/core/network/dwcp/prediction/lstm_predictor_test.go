package prediction

import (
	"errors"
	"math"
	"path/filepath"
	"testing"
	"time"

	"github.com/khryptorgraphics/novacron/backend/core/network/dwcp/onnxinfer"
)

// fixtureModel is a stand-in for the datacenter LSTM with the same shapes
// (input [1,10,6], output [1,4]): it returns the first four features of the
// last timestep, so a correct normalise/denormalise round trip reproduces the
// newest sample. Regenerate with onnxinfer/testdata/gen_models.py.
var fixtureModel = filepath.Join("..", "onnxinfer", "testdata", "last_step_10x6.onnx")

// newFixturePredictor loads fixtureModel, skipping when ONNX Runtime is not
// usable in this process (no cgo, or no libonnxruntime 1.22 at
// onnxinfer.LibraryPath(); set NOVACRON_ONNXRUNTIME_LIB).
func newFixturePredictor(t testing.TB) *LSTMPredictor {
	t.Helper()
	p, err := NewLSTMPredictor(fixtureModel)
	if errors.Is(err, onnxinfer.ErrUnavailable) {
		t.Skipf("ONNX Runtime not usable here (set %s): %v", onnxinfer.LibraryEnv, err)
	}
	if err != nil {
		t.Fatalf("NewLSTMPredictor: %v", err)
	}
	t.Cleanup(p.Close)
	return p
}

func sampleHistory(n int) []NetworkSample {
	history := make([]NetworkSample, n)
	for i := range history {
		history[i] = NetworkSample{
			Timestamp:     time.Now().Add(time.Duration(i-n) * time.Second),
			BandwidthMbps: 100 + float64(i)*10,
			LatencyMs:     5 + float64(i),
			PacketLoss:    0.001 * float64(i),
			JitterMs:      0.5 + float64(i)/10,
			TimeOfDay:     12,
			DayOfWeek:     3,
		}
	}
	return history
}

func TestLSTMPredictorRoundTripsNewestSample(t *testing.T) {
	p := newFixturePredictor(t)
	history := sampleHistory(15)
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
	if pred.Confidence != 0.5 {
		t.Errorf("confidence of a fresh model = %v, want 0.5", pred.Confidence)
	}
	if m := p.GetMetrics(); m.InferenceCount != 1 {
		t.Errorf("InferenceCount = %d, want 1", m.InferenceCount)
	}
}

func TestLSTMPredictorRejectsShortHistory(t *testing.T) {
	p := newFixturePredictor(t)
	if _, err := p.Predict(sampleHistory(9)); err == nil {
		t.Fatal("Predict accepted 9 samples; the model needs 10")
	}
}

func TestLSTMPredictorReloadKeepsOldModelOnFailure(t *testing.T) {
	p := newFixturePredictor(t)
	if err := p.ReloadModel(filepath.Join(t.TempDir(), "absent.onnx")); err == nil {
		t.Fatal("ReloadModel of a missing file succeeded")
	}
	if _, err := p.Predict(sampleHistory(10)); err != nil {
		t.Fatalf("Predict after a failed reload: %v", err)
	}
	if err := p.ReloadModel(fixtureModel); err != nil {
		t.Fatalf("ReloadModel: %v", err)
	}
	if _, err := p.Predict(sampleHistory(10)); err != nil {
		t.Fatalf("Predict after reload: %v", err)
	}
}

func TestLSTMPredictorParseOutputClamps(t *testing.T) {
	p := &LSTMPredictor{outputCount: 4}
	pred, err := p.parseOutput([]float32{-0.5, -1, 2, -3})
	if err != nil {
		t.Fatalf("parseOutput: %v", err)
	}
	if pred.PredictedBandwidthMbps != 0 || pred.PredictedLatencyMs != 0 ||
		pred.PredictedPacketLoss != 1 || pred.PredictedJitterMs != 0 {
		t.Fatalf("out-of-range output not clamped: %+v", pred)
	}
	if _, err := p.parseOutput([]float32{1, 2, 3}); err == nil {
		t.Fatal("parseOutput accepted 3 values")
	}
}

func TestLSTMPredictorUpdateActualIdleLink(t *testing.T) {
	p := &LSTMPredictor{}
	p.predictions = []PredictionRecord{{
		Timestamp: time.Now().Add(-time.Second),
		Predicted: BandwidthPrediction{PredictedBandwidthMbps: 0.5, PredictedLatencyMs: 0.5},
	}}
	p.UpdateActual(time.Now(), NetworkSample{})
	if e := p.predictions[0].Error; math.IsInf(e, 0) || math.IsNaN(e) || e != 0.5 {
		t.Fatalf("error against an idle link = %v, want 0.5", e)
	}
}

func TestNewLSTMPredictorMissingModel(t *testing.T) {
	if _, err := NewLSTMPredictor(filepath.Join(t.TempDir(), "absent.onnx")); err == nil {
		t.Fatal("NewLSTMPredictor of a missing file succeeded")
	}
}

func BenchmarkLSTMPredict(b *testing.B) {
	p := newFixturePredictor(b)
	history := sampleHistory(10)
	b.ResetTimer()
	for range b.N {
		if _, err := p.Predict(history); err != nil {
			b.Fatal(err)
		}
	}
}
