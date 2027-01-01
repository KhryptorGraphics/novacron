package autoscaling

import (
	"errors"
	"fmt"
	"math"
	"sync"
	"time"
)

// ErrInsufficientData reports that there are not enough samples to fit a trend.
var ErrInsufficientData = errors.New("not enough samples to fit a trend")

const (
	// trendWindow is how far behind the newest sample the fit reaches.
	trendWindow = 30 * time.Minute
	// minTrendSamples and minTrendSpan are the least data a line is fitted to.
	minTrendSamples = 10
	minTrendSpan    = 5 * time.Minute
	// trendStep is the change over the horizon up to which a trend counts as stable.
	trendStep = 0.05
)

// TrendPredictor forecasts CPU and memory use (fractions of capacity) by
// fitting a least-squares line over time to the samples of the last
// trendWindow and extending it over the horizon. Data without a slope gives
// the moving average. It models neither seasonality nor anomalies.
type TrendPredictor struct {
	mu        sync.RWMutex
	cpu, mem  trendLine
	newest    time.Time // timestamp of the newest fitted sample; zero until trained
	span      time.Duration
	samples   int
	trainedAt time.Time
}

// trendLine is a fitted series: its value at the newest sample, the change per
// minute and the root mean square of the residuals.
type trendLine struct{ level, perMinute, rmse float64 }

// NewTrendPredictor creates an untrained trend predictor.
func NewTrendPredictor() *TrendPredictor {
	return &TrendPredictor{}
}

// Train fits the trend lines. It returns ErrInsufficientData, and keeps an
// earlier fit, when the window holds too little data.
func (p *TrendPredictor) Train(data []*MetricsData) error {
	var newest time.Time
	for _, d := range data {
		if d.Timestamp.After(newest) {
			newest = d.Timestamp
		}
	}

	cutoff := newest.Add(-trendWindow)
	oldest := newest
	var minutes, cpu, mem []float64
	for _, d := range data {
		if d.Timestamp.Before(cutoff) {
			continue
		}
		if d.Timestamp.Before(oldest) {
			oldest = d.Timestamp
		}
		minutes = append(minutes, d.Timestamp.Sub(newest).Minutes())
		cpu = append(cpu, d.CPUUsage)
		mem = append(mem, d.MemoryUsage)
	}

	span := newest.Sub(oldest)
	if len(minutes) < minTrendSamples || span < minTrendSpan {
		return fmt.Errorf("%w: need %d samples spanning %s, have %d spanning %s",
			ErrInsufficientData, minTrendSamples, minTrendSpan, len(minutes), span.Round(time.Second))
	}

	cpuLine, memLine := fitLine(minutes, cpu), fitLine(minutes, mem)

	p.mu.Lock()
	defer p.mu.Unlock()
	p.cpu, p.mem = cpuLine, memLine
	p.newest, p.span, p.samples = newest, span, len(minutes)
	p.trainedAt = time.Now()
	return nil
}

// Predict extends the fitted lines to horizonMinutes after current. The
// confidence is the quality of the fit, reduced in proportion when the forecast
// reaches further ahead than the fitted data reaches back.
func (p *TrendPredictor) Predict(current *MetricsData, horizonMinutes int) (*ResourcePrediction, error) {
	p.mu.RLock()
	defer p.mu.RUnlock()

	if p.newest.IsZero() {
		return nil, fmt.Errorf("%w: the model needs %d samples spanning %s",
			ErrInsufficientData, minTrendSamples, minTrendSpan)
	}

	now := current.Timestamp
	if now.IsZero() {
		now = time.Now()
	}
	ahead := max(now.Sub(p.newest).Minutes(), 0) + float64(horizonMinutes)

	direction := TrendStable
	switch change := p.cpu.perMinute * float64(horizonMinutes); {
	case change > trendStep:
		direction = TrendIncreasing
	case change < -trendStep:
		direction = TrendDecreasing
	}

	return &ResourcePrediction{
		TargetID:        current.TargetID,
		PredictionTime:  time.Now(),
		HorizonMinutes:  horizonMinutes,
		PredictedCPU:    p.cpu.at(ahead),
		PredictedMemory: p.mem.at(ahead),
		Confidence:      p.fitQuality() * min(p.span.Minutes()/ahead, 1),
		TrendDirection:  direction,
		Metadata: map[string]interface{}{
			"model_type":     "linear_trend",
			"fitted_samples": p.samples,
			"fitted_minutes": p.span.Minutes(),
		},
	}, nil
}

// GetAccuracy returns the quality of the current fit, 0 while untrained.
func (p *TrendPredictor) GetAccuracy() float64 {
	p.mu.RLock()
	defer p.mu.RUnlock()
	return p.fitQuality()
}

// GetModelInfo describes the current fit.
func (p *TrendPredictor) GetModelInfo() ModelInfo {
	p.mu.RLock()
	defer p.mu.RUnlock()

	parameters := map[string]interface{}{
		"window_minutes":   trendWindow.Minutes(),
		"min_samples":      minTrendSamples,
		"min_span_minutes": minTrendSpan.Minutes(),
	}
	if !p.newest.IsZero() {
		parameters["cpu_change_per_minute"] = p.cpu.perMinute
		parameters["memory_change_per_minute"] = p.mem.perMinute
	}

	return ModelInfo{
		ModelType:  "linear_trend",
		Version:    "1.0.0",
		TrainedAt:  p.trainedAt,
		DataPoints: p.samples,
		Accuracy:   p.fitQuality(),
		Parameters: parameters,
	}
}

// fitQuality is 1 minus the larger residual error of the two fits. The caller
// holds p.mu.
func (p *TrendPredictor) fitQuality() float64 {
	if p.newest.IsZero() {
		return 0
	}
	return clampFraction(1 - max(p.cpu.rmse, p.mem.rmse))
}

// at returns the fitted value the given minutes after the newest sample.
func (l trendLine) at(minutes float64) float64 {
	return clampFraction(l.level + l.perMinute*minutes)
}

// fitLine is the ordinary least-squares line through (x[i], y[i]). x is in
// minutes relative to the newest sample and must not be constant.
func fitLine(x, y []float64) trendLine {
	n := float64(len(x))
	var sumX, sumY float64
	for i := range x {
		sumX += x[i]
		sumY += y[i]
	}
	meanX, meanY := sumX/n, sumY/n

	var sxx, sxy float64
	for i := range x {
		dx := x[i] - meanX
		sxx += dx * dx
		sxy += dx * (y[i] - meanY)
	}
	line := trendLine{perMinute: sxy / sxx}
	line.level = meanY - line.perMinute*meanX

	var squares float64
	for i := range x {
		residual := y[i] - (line.level + line.perMinute*x[i])
		squares += residual * residual
	}
	line.rmse = math.Sqrt(squares / n)
	return line
}

func clampFraction(v float64) float64 {
	return min(max(v, 0), 1)
}
