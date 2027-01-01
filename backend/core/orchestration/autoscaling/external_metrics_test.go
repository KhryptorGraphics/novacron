package autoscaling

import (
	"testing"
	"time"

	"github.com/sirupsen/logrus"
	"github.com/stretchr/testify/require"
)

// TestUpdateMetricsStoresSample: an externally supplied sample is stored in
// the collector history (it used to be logged and dropped), so later
// decisions and predictions can see it.
func TestUpdateMetricsStoresSample(t *testing.T) {
	as := NewDefaultAutoScaler(logrus.New(), nil)
	now := time.Now()
	require.NoError(t, as.UpdateMetrics(&MetricsData{
		TargetID: "host", CPUUsage: 0.6, MemoryUsage: 0.5, Timestamp: now,
	}))

	collector, ok := as.metricsCollector.(*DefaultMetricsCollector)
	require.True(t, ok)
	history, err := collector.GetHistoricalMetrics(now.Add(-time.Minute), now.Add(time.Minute))
	require.NoError(t, err)
	require.Len(t, history, 1)
	if history[0].CPUUsage != 0.6 {
		t.Fatalf("stored cpu = %v", history[0].CPUUsage)
	}
	require.Error(t, as.UpdateMetrics(nil))
}
