package autoscaling

import (
	"fmt"
	"sync/atomic"
	"testing"
	"time"

	"github.com/khryptorgraphics/novacron/backend/core/orchestration/events"
	"github.com/sirupsen/logrus"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestDefaultAutoScaler(t *testing.T) {
	logger := logrus.New()
	logger.SetLevel(logrus.ErrorLevel) // Reduce noise in tests

	eventBus := events.NewNATSEventBus(logger)
	autoScaler := NewDefaultAutoScaler(logger, eventBus)
	require.NoError(t, autoScaler.SetMetricsSource(func() (*MetricsData, error) {
		return &MetricsData{
			Timestamp: time.Now(), TargetID: "test", TargetType: "node",
			CPUUsage: 0.1, MemoryUsage: 0.2,
		}, nil
	}))

	t.Run("StartAndStopMonitoring", func(t *testing.T) {
		err := autoScaler.StartMonitoring()
		require.NoError(t, err)

		// Try to start again - should fail
		err = autoScaler.StartMonitoring()
		assert.Error(t, err)

		err = autoScaler.StopMonitoring()
		require.NoError(t, err)

		// Try to stop again - should fail
		err = autoScaler.StopMonitoring()
		assert.Error(t, err)
	})

	t.Run("AddRemoveTargets", func(t *testing.T) {
		target := &AutoScalerTarget{
			ID:      "test-target",
			Type:    "vm",
			Enabled: true,
			Thresholds: &ScalingThresholds{
				CPUScaleUpThreshold:      0.8,
				CPUScaleDownThreshold:    0.2,
				MemoryScaleUpThreshold:   0.8,
				MemoryScaleDownThreshold: 0.2,
				MinReplicas:              1,
				MaxReplicas:              10,
				CooldownPeriod:           5 * time.Minute,
				PredictionWeight:         0.3,
			},
		}

		err := autoScaler.AddTarget(target)
		require.NoError(t, err)

		targets := autoScaler.GetTargets()
		assert.Len(t, targets, 1)
		assert.Equal(t, "test-target", targets["test-target"].ID)

		err = autoScaler.RemoveTarget("test-target")
		require.NoError(t, err)

		targets = autoScaler.GetTargets()
		assert.Len(t, targets, 0)
	})

	t.Run("GetScalingDecisionWithoutTarget", func(t *testing.T) {
		_, err := autoScaler.GetScalingDecision("non-existent")
		assert.Error(t, err)
	})

	t.Run("GetScalingDecisionWithDisabledTarget", func(t *testing.T) {
		target := &AutoScalerTarget{
			ID:      "disabled-target",
			Type:    "vm",
			Enabled: false,
		}

		err := autoScaler.AddTarget(target)
		require.NoError(t, err)

		decision, err := autoScaler.GetScalingDecision("disabled-target")
		require.NoError(t, err)
		assert.Equal(t, ScalingActionNoAction, decision.Action)
		assert.Contains(t, decision.Reason, "disabled")

		autoScaler.RemoveTarget("disabled-target")
	})

	t.Run("GetStatus", func(t *testing.T) {
		status := autoScaler.GetStatus()
		assert.NotNil(t, status)
		assert.False(t, status.Running)
		assert.Equal(t, 0, status.TargetsCount)
	})
}

func fixedSample() *MetricsData {
	return &MetricsData{
		Timestamp:   time.Now(),
		TargetID:    "host",
		TargetType:  "node",
		CPUUsage:    0.42,
		MemoryUsage: 0.55,
		NetworkIO:   1.5,
	}
}

func TestMetricsCollector(t *testing.T) {
	logger := logrus.New()
	logger.SetLevel(logrus.ErrorLevel)

	collector := NewDefaultMetricsCollector(logger)

	// Subscribers registered by one subtest stay subscribed and are invoked
	// from notifySubscribers goroutines during later subtests, so every
	// "called" flag is atomic.
	t.Run("CollectMetricsWithoutSource", func(t *testing.T) {
		var called atomic.Bool
		require.NoError(t, collector.Subscribe(MetricsHandlerFunc(func(*MetricsData) error {
			called.Store(true)
			return nil
		})))

		metrics, err := collector.CollectMetrics()
		require.Error(t, err)
		assert.Nil(t, metrics)
		time.Sleep(20 * time.Millisecond)
		assert.False(t, called.Load())

		err = collector.StartCollection()
		require.Error(t, err)
	})

	collector.SetSource(func() (*MetricsData, error) {
		sample := fixedSample()
		return sample, nil
	})

	t.Run("CollectMetrics", func(t *testing.T) {
		metrics, err := collector.CollectMetrics()
		require.NoError(t, err)
		assert.NotNil(t, metrics)
		assert.Equal(t, "host", metrics.TargetID)
		assert.Equal(t, 0.42, metrics.CPUUsage)
		assert.Equal(t, 0.55, metrics.MemoryUsage)
	})

	t.Run("SourceErrorIsNotPublished", func(t *testing.T) {
		collector.SetSource(func() (*MetricsData, error) {
			return nil, fmt.Errorf("host cpu was not measured")
		})
		t.Cleanup(func() {
			collector.SetSource(func() (*MetricsData, error) {
				return fixedSample(), nil
			})
		})
		var called atomic.Bool
		require.NoError(t, collector.Subscribe(MetricsHandlerFunc(func(*MetricsData) error {
			called.Store(true)
			return nil
		})))
		metrics, err := collector.CollectMetrics()
		require.Error(t, err)
		assert.Nil(t, metrics)
		time.Sleep(20 * time.Millisecond)
		assert.False(t, called.Load())
	})

	t.Run("GetHistoricalMetrics", func(t *testing.T) {
		// Collect some metrics first
		collector.CollectMetrics()
		time.Sleep(10 * time.Millisecond)
		collector.CollectMetrics()

		end := time.Now()
		start := end.Add(-1 * time.Hour)

		metrics, err := collector.GetHistoricalMetrics(start, end)
		require.NoError(t, err)
		assert.True(t, len(metrics) >= 1)
	})

	t.Run("Subscribe", func(t *testing.T) {
		var called atomic.Bool
		handler := MetricsHandlerFunc(func(metrics *MetricsData) error {
			assert.NotNil(t, metrics)
			called.Store(true)
			return nil
		})

		err := collector.Subscribe(handler)
		require.NoError(t, err)

		// Collect metrics to trigger handler
		collector.CollectMetrics()

		assert.Eventually(t, called.Load, time.Second, 5*time.Millisecond)
	})

	t.Run("StartStopCollection", func(t *testing.T) {
		err := collector.StartCollection()
		require.NoError(t, err)

		// Give collection time to run
		time.Sleep(50 * time.Millisecond)

		err = collector.StopCollection()
		require.NoError(t, err)
	})
}

func TestScalingDecisionEngine(t *testing.T) {
	logger := logrus.New()
	logger.SetLevel(logrus.ErrorLevel)

	engine := NewDefaultScalingDecisionEngine(logger)

	t.Run("SetGetThresholds", func(t *testing.T) {
		thresholds := &ScalingThresholds{
			CPUScaleUpThreshold:      0.8,
			CPUScaleDownThreshold:    0.2,
			MemoryScaleUpThreshold:   0.8,
			MemoryScaleDownThreshold: 0.2,
			MinReplicas:              1,
			MaxReplicas:              5,
			CooldownPeriod:           2 * time.Minute,
			PredictionWeight:         0.3,
		}

		err := engine.SetThresholds(thresholds)
		require.NoError(t, err)

		retrievedThresholds := engine.GetThresholds()
		assert.Equal(t, thresholds.CPUScaleUpThreshold, retrievedThresholds.CPUScaleUpThreshold)
		assert.Equal(t, thresholds.MaxReplicas, retrievedThresholds.MaxReplicas)
	})

	t.Run("MakeDecisionScaleUp", func(t *testing.T) {
		prediction := &ResourcePrediction{
			TargetID:        "test-target",
			PredictedCPU:    0.9,
			PredictedMemory: 0.8,
			Confidence:      0.8,
			TrendDirection:  TrendIncreasing,
		}

		current := &MetricsData{
			TargetID:    "test-target",
			CPUUsage:    0.85,
			MemoryUsage: 0.75,
			ActiveVMs:   3,
		}

		decision, err := engine.MakeDecision(prediction, current, nil)
		require.NoError(t, err)
		assert.Equal(t, "test-target", decision.TargetID)
		assert.Equal(t, ScalingActionScaleUp, decision.Action)
		assert.True(t, decision.TargetScale > decision.CurrentScale)
	})

	t.Run("MakeDecisionScaleDown", func(t *testing.T) {
		// Create a fresh engine to avoid state interference
		freshEngine := NewDefaultScalingDecisionEngine(logger)

		// Set thresholds that will allow scale down
		thresholds := &ScalingThresholds{
			CPUScaleUpThreshold:      0.8,
			CPUScaleDownThreshold:    0.2, // Set higher than test data
			MemoryScaleUpThreshold:   0.8,
			MemoryScaleDownThreshold: 0.2, // Set higher than test data
			MinReplicas:              1,
			MaxReplicas:              10,
			CooldownPeriod:           2 * time.Minute,
			PredictionWeight:         0.3,
		}
		err := freshEngine.SetThresholds(thresholds)
		require.NoError(t, err)

		prediction := &ResourcePrediction{
			TargetID:        "test-target",
			PredictedCPU:    0.1,
			PredictedMemory: 0.1,
			Confidence:      0.8,
			TrendDirection:  TrendDecreasing,
		}

		current := &MetricsData{
			TargetID:    "test-target",
			CPUUsage:    0.1, // Below both CPU and Memory thresholds
			MemoryUsage: 0.1, // Below both thresholds
			ActiveVMs:   5,
		}

		decision, err := freshEngine.MakeDecision(prediction, current, nil)
		require.NoError(t, err)
		assert.Equal(t, ScalingActionScaleDown, decision.Action)
		assert.True(t, decision.TargetScale < decision.CurrentScale)
	})

	t.Run("MakeDecisionNoAction", func(t *testing.T) {
		prediction := &ResourcePrediction{
			TargetID:        "test-target",
			PredictedCPU:    0.5,
			PredictedMemory: 0.4,
			Confidence:      0.8,
			TrendDirection:  TrendStable,
		}

		current := &MetricsData{
			TargetID:    "test-target",
			CPUUsage:    0.45,
			MemoryUsage: 0.5,
			ActiveVMs:   3,
		}

		decision, err := engine.MakeDecision(prediction, current, nil)
		require.NoError(t, err)
		assert.Equal(t, ScalingActionNoAction, decision.Action)
		assert.Equal(t, decision.CurrentScale, decision.TargetScale)
	})

	t.Run("CooldownPeriod", func(t *testing.T) {
		// Set short cooldown for testing
		thresholds := engine.GetThresholds()
		thresholds.CooldownPeriod = 100 * time.Millisecond
		engine.SetThresholds(thresholds)

		prediction := &ResourcePrediction{
			TargetID:        "cooldown-target",
			PredictedCPU:    0.9,
			PredictedMemory: 0.8,
			Confidence:      0.8,
			TrendDirection:  TrendIncreasing,
		}

		current := &MetricsData{
			TargetID:    "cooldown-target",
			CPUUsage:    0.85,
			MemoryUsage: 0.75,
			ActiveVMs:   3,
		}

		// First decision should trigger scaling
		decision1, err := engine.MakeDecision(prediction, current, nil)
		require.NoError(t, err)
		assert.Equal(t, ScalingActionScaleUp, decision1.Action)

		// Second decision immediately after should be in cooldown
		decision2, err := engine.MakeDecision(prediction, current, nil)
		require.NoError(t, err)
		assert.Equal(t, ScalingActionNoAction, decision2.Action)
		assert.Contains(t, decision2.Reason, "cooldown")

		// Wait for cooldown to expire
		time.Sleep(150 * time.Millisecond)

		// Third decision should work again
		decision3, err := engine.MakeDecision(prediction, current, nil)
		require.NoError(t, err)
		assert.Equal(t, ScalingActionScaleUp, decision3.Action)
	})

	t.Run("GetScaleState", func(t *testing.T) {
		// Trigger a scaling decision first
		prediction := &ResourcePrediction{
			TargetID:     "state-target",
			PredictedCPU: 0.9,
			Confidence:   0.8,
		}

		current := &MetricsData{
			TargetID:  "state-target",
			CPUUsage:  0.85,
			ActiveVMs: 2,
		}

		engine.MakeDecision(prediction, current, nil)

		state, exists := engine.GetScaleState("state-target")
		assert.True(t, exists)
		assert.NotNil(t, state)
		assert.True(t, len(state.ScaleHistory) > 0)
	})
}

// rampSamples are one sample every 30s ending at end. CPU starts at start and
// grows by perMinute; memory stays at 0.4.
func rampSamples(end time.Time, count int, start, perMinute float64) []*MetricsData {
	first := end.Add(-time.Duration(count-1) * 30 * time.Second)
	samples := make([]*MetricsData, count)
	for i := range samples {
		at := first.Add(time.Duration(i) * 30 * time.Second)
		samples[i] = &MetricsData{
			Timestamp: at, TargetID: "host",
			CPUUsage: start + perMinute*at.Sub(first).Minutes(), MemoryUsage: 0.4,
		}
	}
	return samples
}

func TestTrendPredictor(t *testing.T) {
	end := time.Now()

	t.Run("ExtendsTheTrendOfTheSamples", func(t *testing.T) {
		predictor := NewTrendPredictor()
		samples := rampSamples(end, 41, 0.2, 0.01) // 20 minutes, from 0.2 to 0.4
		require.NoError(t, predictor.Train(samples))
		newest := samples[len(samples)-1]

		prediction, err := predictor.Predict(newest, 10)
		require.NoError(t, err)
		assert.InDelta(t, 0.5, prediction.PredictedCPU, 1e-9)
		assert.InDelta(t, 0.4, prediction.PredictedMemory, 1e-9)
		assert.Equal(t, TrendIncreasing, prediction.TrendDirection)
		assert.InDelta(t, 1.0, prediction.Confidence, 1e-9)

		// Twice as far ahead as the data reaches back: half as confident.
		far, err := predictor.Predict(newest, 40)
		require.NoError(t, err)
		assert.InDelta(t, 0.8, far.PredictedCPU, 1e-9)
		assert.InDelta(t, 0.5, far.Confidence, 1e-9)

		info := predictor.GetModelInfo()
		assert.Equal(t, "linear_trend", info.ModelType)
		assert.Equal(t, 41, info.DataPoints)
		assert.InDelta(t, 1.0, info.Accuracy, 1e-9)
	})

	t.Run("NoSlopeGivesTheAverage", func(t *testing.T) {
		samples := rampSamples(end, 41, 0, 0)
		for i, sample := range samples {
			sample.CPUUsage = 0.3 + 0.2*float64(i%2)
		}
		predictor := NewTrendPredictor()
		require.NoError(t, predictor.Train(samples))

		prediction, err := predictor.Predict(samples[len(samples)-1], 20)
		require.NoError(t, err)
		assert.InDelta(t, (21*0.3+20*0.5)/41, prediction.PredictedCPU, 1e-9)
		assert.Equal(t, TrendStable, prediction.TrendDirection)
		assert.Less(t, prediction.Confidence, 0.95, "a noisy series is not a certain forecast")
	})

	t.Run("FitsRecentSamplesOnly", func(t *testing.T) {
		old := rampSamples(end.Add(-2*time.Hour), 40, 0.9, 0)
		predictor := NewTrendPredictor()
		require.NoError(t, predictor.Train(append(old, rampSamples(end, 20, 0.2, 0)...)))

		prediction, err := predictor.Predict(&MetricsData{Timestamp: end}, 10)
		require.NoError(t, err)
		assert.InDelta(t, 0.2, prediction.PredictedCPU, 1e-9)
		assert.Equal(t, 20, predictor.GetModelInfo().DataPoints)
	})

	t.Run("NeedsEnoughData", func(t *testing.T) {
		predictor := NewTrendPredictor()
		_, err := predictor.Predict(&MetricsData{}, 10)
		require.ErrorIs(t, err, ErrInsufficientData)

		require.ErrorIs(t, predictor.Train(nil), ErrInsufficientData)
		require.ErrorIs(t, predictor.Train(rampSamples(end, 9, 0.2, 0.01)), ErrInsufficientData, "too few")
		burst := rampSamples(end, 20, 0.2, 0.01)
		for i, sample := range burst {
			sample.Timestamp = end.Add(time.Duration(i-len(burst)) * time.Second)
		}
		require.ErrorIs(t, predictor.Train(burst), ErrInsufficientData, "too close together")
		assert.Zero(t, predictor.GetModelInfo().DataPoints)
	})
}

func newQuietAutoScaler(t *testing.T, source MetricsSource) *DefaultAutoScaler {
	t.Helper()
	logger := logrus.New()
	logger.SetLevel(logrus.ErrorLevel)
	autoScaler := NewDefaultAutoScaler(logger, nil)
	require.NoError(t, autoScaler.SetMetricsSource(source))
	return autoScaler
}

func TestMonitoringCycleTrainsTheModel(t *testing.T) {
	// The source replays one sample a minute, CPU rising by 0.01 each.
	start := time.Now().Add(-20 * time.Minute)
	minute := 0
	autoScaler := newQuietAutoScaler(t, func() (*MetricsData, error) {
		minute++
		return &MetricsData{
			Timestamp: start.Add(time.Duration(minute) * time.Minute), TargetID: "host",
			CPUUsage: 0.3 + 0.01*float64(minute), MemoryUsage: 0.5,
		}, nil
	})
	require.NoError(t, autoScaler.AddTarget(&AutoScalerTarget{ID: "web", Type: "vm", Enabled: true}))

	before, err := autoScaler.GetScalingDecision("web")
	require.NoError(t, err)
	assert.True(t, before.RecommendationOnly)
	assert.Equal(t, "web", before.TargetID)
	assert.Contains(t, before.Reason, "no forecast")
	assert.Equal(t, "unavailable", before.Metadata["forecast"])

	for range 12 {
		autoScaler.performMonitoringCycle()
	}

	prediction, err := autoScaler.GetPrediction("web", 10)
	require.NoError(t, err)
	assert.Equal(t, "web", prediction.TargetID)
	assert.Equal(t, "host", prediction.Metadata["samples_from"])
	assert.InDelta(t, 0.3+0.01*float64(minute+10), prediction.PredictedCPU, 1e-9)
	assert.GreaterOrEqual(t, autoScaler.GetStatus().ModelInfo.DataPoints, 10)

	after, err := autoScaler.GetScalingDecision("web")
	require.NoError(t, err)
	assert.NotContains(t, after.Reason, "no forecast")

	_, err = autoScaler.GetPrediction("unknown", 10)
	assert.Error(t, err)
}

func TestThresholdsApplyToTheirTargetOnly(t *testing.T) {
	autoScaler := newQuietAutoScaler(t, func() (*MetricsData, error) {
		return &MetricsData{TargetID: "host", CPUUsage: 0.6, MemoryUsage: 0.5, ActiveVMs: 2}, nil
	})
	add := func(id string, scaleUpAt float64) {
		require.NoError(t, autoScaler.AddTarget(&AutoScalerTarget{ID: id, Enabled: true, Thresholds: &ScalingThresholds{
			CPUScaleUpThreshold: scaleUpAt, CPUScaleDownThreshold: 0.1,
			MemoryScaleUpThreshold: 0.9, MemoryScaleDownThreshold: 0.1,
			MinReplicas: 1, MaxReplicas: 10, CooldownPeriod: time.Hour,
		}}))
	}
	decide := func(id string) *ScalingDecision {
		decision, err := autoScaler.GetScalingDecision(id)
		require.NoError(t, err)
		return decision
	}
	add("eager", 0.5)
	add("relaxed", 0.9)
	add("eager-too", 0.5)

	assert.Equal(t, ScalingActionScaleUp, decide("eager").Action)
	assert.Equal(t, ScalingActionNoAction, decide("relaxed").Action)
	// The cooldown of one target does not hold another back.
	assert.Equal(t, ScalingActionScaleUp, decide("eager-too").Action)
	assert.Contains(t, decide("eager").Reason, "cooldown")

	// A removed target leaves no cooldown behind.
	require.NoError(t, autoScaler.RemoveTarget("eager"))
	add("eager", 0.5)
	assert.Equal(t, ScalingActionScaleUp, decide("eager").Action)
}

func TestReplicaCountsComeFromTheMeasurement(t *testing.T) {
	replicas, usage := 2, 0.95
	autoScaler := newQuietAutoScaler(t, func() (*MetricsData, error) {
		return &MetricsData{TargetID: "host", CPUUsage: usage, MemoryUsage: usage, ActiveVMs: replicas}, nil
	})
	// No cooldown, so that every call decides again.
	require.NoError(t, autoScaler.AddTarget(&AutoScalerTarget{ID: "web", Enabled: true, Thresholds: &ScalingThresholds{
		CPUScaleUpThreshold: 0.7, CPUScaleDownThreshold: 0.3,
		MemoryScaleUpThreshold: 0.8, MemoryScaleDownThreshold: 0.4,
		MinReplicas: 1, MaxReplicas: 10,
	}}))
	decide := func() *ScalingDecision {
		decision, err := autoScaler.GetScalingDecision("web")
		require.NoError(t, err)
		return decision
	}

	assert.Equal(t, 2, decide().CurrentScale)
	replicas = 5
	counted := decide()
	assert.Equal(t, 5, counted.CurrentScale, "the count follows the latest sample")
	assert.Greater(t, counted.TargetScale, 5)

	// Uncounted: the direction both ways, and no invented numbers.
	replicas = 0
	for want, level := range map[ScalingAction]float64{ScalingActionScaleUp: 0.95, ScalingActionScaleDown: 0.05} {
		usage = level
		decision := decide()
		assert.Equal(t, want, decision.Action)
		assert.Zero(t, decision.CurrentScale, want)
		assert.Zero(t, decision.TargetScale, want)
	}
}

func TestThresholdsMustBeFractions(t *testing.T) {
	autoScaler := newQuietAutoScaler(t, func() (*MetricsData, error) { return fixedSample(), nil })
	thresholds := func(scaleUpAt, scaleDownAt float64) *ScalingThresholds {
		return &ScalingThresholds{
			CPUScaleUpThreshold: scaleUpAt, CPUScaleDownThreshold: scaleDownAt,
			MemoryScaleUpThreshold: 0.8, MemoryScaleDownThreshold: 0.2,
			MinReplicas: 1, MaxReplicas: 10,
		}
	}

	for name, invalid := range map[string]*ScalingThresholds{
		"percentages": thresholds(80, 20),
		"negative":    thresholds(0.8, -0.1),
		"inverted":    thresholds(0.2, 0.8),
	} {
		err := autoScaler.AddTarget(&AutoScalerTarget{ID: "web", Thresholds: invalid})
		assert.ErrorIs(t, err, ErrInvalidThresholds, name)
	}
	assert.Empty(t, autoScaler.GetTargets(), "a rejected target must not be stored")

	// A rejected replacement leaves the stored target as it was.
	require.NoError(t, autoScaler.AddTarget(&AutoScalerTarget{ID: "web", Thresholds: thresholds(0.8, 0.2)}))
	require.ErrorIs(t, autoScaler.AddTarget(&AutoScalerTarget{ID: "web", Thresholds: thresholds(80, 20)}), ErrInvalidThresholds)
	assert.Equal(t, 0.8, autoScaler.GetTargets()["web"].Thresholds.CPUScaleUpThreshold)
}

func TestStatusReportsUptimeWhileMonitoring(t *testing.T) {
	autoScaler := newQuietAutoScaler(t, func() (*MetricsData, error) { return fixedSample(), nil })
	assert.Zero(t, autoScaler.GetStatus().Uptime)

	require.NoError(t, autoScaler.StartMonitoring())
	time.Sleep(20 * time.Millisecond)
	assert.GreaterOrEqual(t, autoScaler.GetStatus().Uptime, 20*time.Millisecond)

	require.NoError(t, autoScaler.StopMonitoring())
	assert.Zero(t, autoScaler.GetStatus().Uptime)
}
func TestHandleMetricsConcurrentWithTargetMutation(t *testing.T) {
	logger := logrus.New()
	logger.SetLevel(logrus.ErrorLevel)
	autoScaler := NewDefaultAutoScaler(logger, events.NewNATSEventBus(logger))

	require.NoError(t, autoScaler.AddTarget(&AutoScalerTarget{
		ID: "seed", Type: "vm", Enabled: true,
	}))

	done := make(chan struct{})
	go func() {
		defer close(done)
		for i := 0; i < 200; i++ {
			id := "t"
			_ = autoScaler.AddTarget(&AutoScalerTarget{ID: id, Type: "vm", Enabled: true})
			_ = autoScaler.HandleMetrics(&MetricsData{
				TargetID: id, CPUUsage: 0.99, MemoryUsage: 0.99,
			})
			_ = autoScaler.RemoveTarget(id)
		}
	}()
	for i := 0; i < 200; i++ {
		require.NoError(t, autoScaler.HandleMetrics(&MetricsData{
			TargetID: "seed", CPUUsage: 0.99, MemoryUsage: 0.99,
		}))
	}
	<-done
}
