package prediction

import (
	"context"
	"encoding/json"
	"io"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"go.uber.org/zap"
)

func TestDataCollector(t *testing.T) {
	t.Run("CreateCollector", func(t *testing.T) {
		collector := NewDataCollector(1*time.Second, 1000)
		require.NotNil(t, collector)
		assert.Equal(t, 1000, collector.maxSamples)
	})

	t.Run("CollectSamples", func(t *testing.T) {
		collector := NewDataCollector(100*time.Millisecond, 100)
		collector.SetProbeTargets([]string{localListener(t)})
		collector.Start()
		defer collector.Stop()

		// Wait for some samples
		time.Sleep(500 * time.Millisecond)

		samples := collector.GetRecentSamples(10)
		assert.NotEmpty(t, samples)
		assert.LessOrEqual(t, len(samples), 10)
	})

	t.Run("GetStatistics", func(t *testing.T) {
		collector := NewDataCollector(100*time.Millisecond, 100)

		// Manually add some samples
		for i := 0; i < 10; i++ {
			sample := NetworkSample{
				Timestamp:     time.Now(),
				BandwidthMbps: 100.0 + float64(i),
				LatencyMs:     20.0 + float64(i),
				PacketLoss:    0.01,
				JitterMs:      2.0,
				TimeOfDay:     12,
				DayOfWeek:     1,
			}
			collector.addSample(sample)
		}

		stats := collector.GetStatistics()
		assert.Equal(t, 10, stats.SampleCount)
		assert.Greater(t, stats.AvgBandwidth, 0.0)
		assert.Greater(t, stats.MaxBandwidth, stats.MinBandwidth)
	})

	t.Run("TimeRangeQuery", func(t *testing.T) {
		collector := NewDataCollector(1*time.Second, 100)

		start := time.Now()
		for i := 0; i < 5; i++ {
			sample := NetworkSample{
				Timestamp:     start.Add(time.Duration(i) * time.Minute),
				BandwidthMbps: 100.0,
				LatencyMs:     20.0,
			}
			collector.addSample(sample)
		}

		// Query middle range
		rangeStart := start.Add(1 * time.Minute)
		rangeEnd := start.Add(4 * time.Minute)
		samples := collector.GetSamplesByTimeRange(rangeStart, rangeEnd)

		assert.Equal(t, 2, len(samples)) // Should get samples at 2 and 3 minutes
	})
}

func TestDataCollectorStopRacingPersistence(t *testing.T) {
	collector := NewDataCollector(time.Hour, 1)
	collector.dataPath = filepath.Join(t.TempDir(), "samples.jsonl")
	// Keep periodic saves active while Stop begins shutting the collector down.
	collector.saveInterval = time.Nanosecond

	nodeID := strings.Repeat("node", 1<<18)
	collector.addSample(NetworkSample{
		Timestamp: time.Now(),
		NodeID:    nodeID,
	})
	collector.Start()

	deadline := time.Now().Add(5 * time.Second)
	for {
		info, err := os.Stat(collector.dataPath)
		if err == nil && info.Size() > 0 {
			break
		}
		if time.Now().After(deadline) {
			collector.Stop()
			t.Fatal("persistence loop did not write a sample")
		}
		time.Sleep(time.Microsecond)
	}

	collector.Stop()

	file, err := os.Open(collector.dataPath)
	require.NoError(t, err)
	defer file.Close()

	decoder := json.NewDecoder(file)
	var got NetworkSample
	require.NoError(t, decoder.Decode(&got))
	assert.Equal(t, nodeID, got.NodeID)

	var extra NetworkSample
	assert.ErrorIs(t, decoder.Decode(&extra), io.EOF)
}

// newFixtureService builds a PredictionService on the fixture model (see
// lstm_predictor_test.go), skipping when ONNX Runtime is not usable here.
func newFixtureService(t *testing.T) *PredictionService {
	t.Helper()
	newFixturePredictor(t) // probe: skips without ONNX Runtime
	service, err := NewPredictionService(fixtureModel, time.Minute)
	require.NoError(t, err)
	// Keep Stop's final save out of /var/lib.
	service.collector.dataPath = filepath.Join(t.TempDir(), "samples.jsonl")
	t.Cleanup(func() { _ = service.Stop() })
	return service
}

func TestPredictionService(t *testing.T) {
	t.Run("TwoServicesInOneProcess", func(t *testing.T) {
		// Per-instance metric registration used to panic on the second one.
		newFixtureService(t)
		newFixtureService(t)
	})

	t.Run("StartStopLifecycle", func(t *testing.T) {
		service := newFixtureService(t)
		assert.False(t, service.IsRunning(), "a new service must not report running")
		require.NoError(t, service.Start(context.Background()))
		assert.True(t, service.IsRunning())
		assert.Error(t, service.Start(context.Background()), "second Start must fail")
		require.NoError(t, service.Stop())
		assert.False(t, service.IsRunning())
	})

	t.Run("UpdatePredictionUsesNewestSamples", func(t *testing.T) {
		service := newFixtureService(t)
		service.updatePrediction()
		assert.Nil(t, service.GetPrediction(), "no prediction before 10 samples")

		history := sampleHistory(12)
		for _, s := range history {
			service.collector.addSample(s)
		}
		service.updatePrediction()
		pred := service.GetPrediction()
		require.NotNil(t, pred)
		assert.InDelta(t, history[11].BandwidthMbps, pred.PredictedBandwidthMbps, 0.5)
		assert.InDelta(t, history[11].LatencyMs, pred.PredictedLatencyMs, 0.01)
		assert.Equal(t, "v1", pred.ModelVersion)
	})

	t.Run("OptimalStreamCount", func(t *testing.T) {
		service := &PredictionService{}
		assert.Equal(t, 4, service.GetOptimalStreamCount(), "default without a prediction")

		service.currentPrediction = &BandwidthPrediction{
			PredictedBandwidthMbps: 200.0,
			PredictedLatencyMs:     30.0,
			PredictedPacketLoss:    0.01,
			Confidence:             0.85,
		}
		assert.Equal(t, 10, service.GetOptimalStreamCount()) // 200/20 - 30/50

		service.currentPrediction.PredictedPacketLoss = 0.05
		assert.Equal(t, 7, service.GetOptimalStreamCount()) // 10 * 3/4

		service.currentPrediction.Confidence = 0.4
		assert.Equal(t, 4, service.GetOptimalStreamCount(), "low confidence uses the default")
	})

	t.Run("OptimalBufferSize", func(t *testing.T) {
		service := &PredictionService{}
		assert.Equal(t, 65536, service.GetOptimalBufferSize(), "default without a prediction")

		service.currentPrediction = &BandwidthPrediction{
			PredictedBandwidthMbps: 100.0,
			PredictedLatencyMs:     50.0,
			PredictedJitterMs:      5.0,
			Confidence:             0.8,
		}
		// BDP 12.5 MB/s * 50 ms = 625000, jitter 5 ms * 12.5 MB/s = 62500.
		assert.Equal(t, 687500, service.GetOptimalBufferSize())

		service.currentPrediction.PredictedBandwidthMbps = 10000
		assert.Equal(t, 1048576, service.GetOptimalBufferSize(), "capped at 1 MiB")
	})
}

func newTestOptimizer(pred *BandwidthPrediction) *AMSTOptimizer {
	return NewAMSTOptimizer(&PredictionService{currentPrediction: pred}, zap.NewNop())
}

func TestAMSTOptimizer(t *testing.T) {
	t.Run("CreateOptimizer", func(t *testing.T) {
		o := newTestOptimizer(nil)
		params := o.GetCurrentParameters()
		assert.Equal(t, 16, params.NumStreams)
		assert.Equal(t, 65536, params.BufferSize)
		assert.Zero(t, params.Confidence)
	})

	t.Run("CalculateOptimalParameters", func(t *testing.T) {
		o := newTestOptimizer(nil)
		cases := []struct {
			pred           BandwidthPrediction
			streams, chunk int
			buffer         int
		}{
			// 10 streams, BDP 12.5 MB/s * 20 ms = 250000.
			{BandwidthPrediction{PredictedBandwidthMbps: 100, PredictedLatencyMs: 20}, 10, 25000, 250000},
			// 50 streams * 3/4 for loss; BDP capped at 1 MiB; chunk halved for loss.
			{BandwidthPrediction{PredictedBandwidthMbps: 500, PredictedLatencyMs: 100, PredictedPacketLoss: 0.05}, 37, 14169, 1048576},
			// 5 * 1.3 = 6, * 3/4 = 4; chunk floor 8 KiB.
			{BandwidthPrediction{PredictedBandwidthMbps: 50, PredictedLatencyMs: 10, PredictedPacketLoss: 0.05}, 4, 8192, 62500},
		}
		for _, c := range cases {
			p := o.calculateOptimalParameters(&c.pred)
			assert.Equal(t, c.streams, p.NumStreams, "streams for %+v", c.pred)
			assert.Equal(t, c.buffer, p.BufferSize, "buffer for %+v", c.pred)
			assert.Equal(t, c.chunk, p.ChunkSize, "chunk for %+v", c.pred)
			assert.Equal(t, p.BufferSize*p.NumStreams, p.WindowSize)
		}
	})

	t.Run("OptimizeAppliesOnlyConfidentPredictions", func(t *testing.T) {
		pred := &BandwidthPrediction{PredictedBandwidthMbps: 100, PredictedLatencyMs: 20, Confidence: 0.7}
		o := newTestOptimizer(pred)
		o.optimizeParameters()
		history := o.GetOptimizationHistory()
		require.Len(t, history, 1)
		assert.False(t, history[0].Applied, "0.7 is recorded but not applied")
		assert.Equal(t, 16, o.GetCurrentParameters().NumStreams)

		pred.Confidence = 0.9
		o.optimizeParameters()
		assert.True(t, o.GetOptimizationHistory()[1].Applied)
		assert.Equal(t, 10, o.GetCurrentParameters().NumStreams)

		pred.Confidence = 0.5
		o.optimizeParameters()
		assert.Len(t, o.GetOptimizationHistory(), 2, "below 0.6 nothing is recorded")
	})

	t.Run("PreemptiveOptimization", func(t *testing.T) {
		pred := &BandwidthPrediction{PredictedBandwidthMbps: 50, PredictedLatencyMs: 50, Confidence: 0.84}
		o := newTestOptimizer(pred)
		assert.Nil(t, o.PreemptiveOptimization(), "needs confidence >= 0.85")

		pred.Confidence = 0.9
		params := o.PreemptiveOptimization()
		require.NotNil(t, params, "5 streams vs current 16 is a significant change")
		assert.Equal(t, 5, params.NumStreams)

		pred.PredictedBandwidthMbps = 160 // 16 streams: matches current
		assert.Nil(t, o.PreemptiveOptimization())
	})
}

func TestNetworkSample(t *testing.T) {
	t.Run("CreateSample", func(t *testing.T) {
		sample := NetworkSample{
			Timestamp:     time.Now(),
			BandwidthMbps: 100.0,
			LatencyMs:     20.0,
			PacketLoss:    0.01,
			JitterMs:      2.0,
			TimeOfDay:     14,
			DayOfWeek:     3,
			NodeID:        "node1",
			PeerID:        "peer1",
		}

		assert.Greater(t, sample.BandwidthMbps, 0.0)
		assert.Greater(t, sample.LatencyMs, 0.0)
		assert.GreaterOrEqual(t, sample.PacketLoss, 0.0)
		assert.LessOrEqual(t, sample.PacketLoss, 1.0)
		assert.GreaterOrEqual(t, sample.TimeOfDay, 0)
		assert.LessOrEqual(t, sample.TimeOfDay, 23)
		assert.GreaterOrEqual(t, sample.DayOfWeek, 0)
		assert.LessOrEqual(t, sample.DayOfWeek, 6)
	})
}

func TestBandwidthPrediction(t *testing.T) {
	t.Run("CreatePrediction", func(t *testing.T) {
		prediction := BandwidthPrediction{
			PredictedBandwidthMbps: 150.0,
			PredictedLatencyMs:     25.0,
			PredictedPacketLoss:    0.005,
			PredictedJitterMs:      3.0,
			Confidence:             0.85,
			ValidUntil:             time.Now().Add(15 * time.Minute),
			ModelVersion:           "v1",
			PredictionTime:         time.Now(),
		}

		assert.Greater(t, prediction.PredictedBandwidthMbps, 0.0)
		assert.Greater(t, prediction.Confidence, 0.0)
		assert.LessOrEqual(t, prediction.Confidence, 1.0)
		assert.True(t, prediction.ValidUntil.After(time.Now()))
	})

	t.Run("PredictionExpiry", func(t *testing.T) {
		prediction := BandwidthPrediction{
			ValidUntil: time.Now().Add(-1 * time.Minute), // Expired
		}

		assert.True(t, time.Now().After(prediction.ValidUntil))
	})
}

// Benchmarks

func BenchmarkDataCollection(b *testing.B) {
	collector := NewDataCollector(1*time.Second, 10000)

	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		sample := collector.collectSample()
		collector.addSample(sample)
	}
}

func BenchmarkGetRecentSamples(b *testing.B) {
	collector := NewDataCollector(1*time.Second, 10000)

	// Add 1000 samples
	for i := 0; i < 1000; i++ {
		sample := NetworkSample{
			Timestamp:     time.Now(),
			BandwidthMbps: 100.0,
			LatencyMs:     20.0,
		}
		collector.addSample(sample)
	}

	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		_ = collector.GetRecentSamples(10)
	}
}

func BenchmarkCalculateStatistics(b *testing.B) {
	collector := NewDataCollector(1*time.Second, 10000)

	// Add 1000 samples
	for i := 0; i < 1000; i++ {
		sample := NetworkSample{
			Timestamp:     time.Now(),
			BandwidthMbps: 100.0 + float64(i),
			LatencyMs:     20.0 + float64(i%100),
		}
		collector.addSample(sample)
	}

	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		_ = collector.GetStatistics()
	}
}

// Integration tests

func TestIntegrationPredictionPipeline(t *testing.T) {
	t.Run("EndToEndPrediction", func(t *testing.T) {
		// collector samples -> LSTM (fixture model) -> AMST parameters
		service := newFixtureService(t)
		for i := range 10 {
			service.collector.addSample(NetworkSample{
				Timestamp:     time.Now().Add(time.Duration(i-10) * time.Minute),
				BandwidthMbps: 400,
				LatencyMs:     40,
				PacketLoss:    0.001,
				JitterMs:      2,
				TimeOfDay:     10,
				DayOfWeek:     2,
			})
		}
		service.updatePrediction()
		pred := service.GetPrediction()
		require.NotNil(t, pred)
		assert.InDelta(t, 400, pred.PredictedBandwidthMbps, 0.5)

		o := NewAMSTOptimizer(service, zap.NewNop())
		params := o.calculateOptimalParameters(pred)
		// 400 Mbps -> 40 streams; BDP 50 MB/s * 40 ms = 2 MB, capped at 1 MiB.
		assert.Equal(t, 40, params.NumStreams)
		assert.Equal(t, 1048576, params.BufferSize)
		assert.InDelta(t, 400*1e6*0.95/8, float64(params.PacingRate), 100)
	})
}

// Mock helpers for testing

type MockPredictor struct {
	predictions []BandwidthPrediction
	callCount   int
}

func (m *MockPredictor) Predict(history []NetworkSample) (*BandwidthPrediction, error) {
	if m.callCount >= len(m.predictions) {
		m.callCount = 0
	}
	pred := m.predictions[m.callCount]
	m.callCount++
	return &pred, nil
}

func TestMockPredictor(t *testing.T) {
	t.Run("MockPredictions", func(t *testing.T) {
		mock := &MockPredictor{
			predictions: []BandwidthPrediction{
				{PredictedBandwidthMbps: 100, Confidence: 0.9},
				{PredictedBandwidthMbps: 200, Confidence: 0.85},
			},
		}

		history := make([]NetworkSample, 10)
		pred1, err := mock.Predict(history)
		require.NoError(t, err)
		assert.Equal(t, 100.0, pred1.PredictedBandwidthMbps)

		pred2, err := mock.Predict(history)
		require.NoError(t, err)
		assert.Equal(t, 200.0, pred2.PredictedBandwidthMbps)

		// Should cycle back
		pred3, err := mock.Predict(history)
		require.NoError(t, err)
		assert.Equal(t, 100.0, pred3.PredictedBandwidthMbps)
	})
}
