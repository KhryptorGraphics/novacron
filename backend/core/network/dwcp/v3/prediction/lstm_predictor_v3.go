package prediction

import (
	"fmt"
	"math"
	"sync"
	"time"

	"github.com/khryptorgraphics/novacron/backend/core/network/dwcp/onnxinfer"
	"github.com/khryptorgraphics/novacron/backend/core/network/dwcp/prediction"
)

// LSTMPredictorV3 is the v3 LSTM predictor optimized for internet scenarios
// Key differences from v1:
// - Longer sequence length (60 vs 10 timesteps)
// - More complex model (256/128 vs 128/64 LSTM units)
// - Higher dropout for regularization (0.3 vs 0.2)
// - Lower accuracy target (70% vs 85%)
type LSTMPredictorV3 struct {
	model        *onnxinfer.Model
	modelPath    string
	modelVersion string
	loadTime     time.Time
	mu           sync.RWMutex

	// Model parameters (v3 specific)
	sequenceLength int // 60 timesteps for internet
	featureCount   int // 5 features
	outputCount    int // 4 outputs

	// Performance metrics
	inferenceCount uint64
	totalLatency   time.Duration
	predictions    []prediction.PredictionRecord

	// v3 specific: adaptive confidence adjustment
	recentErrors    []float64
	confidenceDecay float64
	minConfidence   float64
	targetAccuracy  float64
}

// Normalisation ranges for internet conditions. The model's outputs use the
// same scales as its inputs.
const (
	v3BandwidthScaleMbps = 1000.0 // max 1 Gbps
	v3LatencyScaleMs     = 500.0
	v3PacketLossScale    = 0.05 // max 5%
	v3JitterScaleMs      = 100.0
)

// NewLSTMPredictorV3 loads the internet LSTM model (input [1,60,5], output
// [1,4]). It fails with an error wrapping onnxinfer.ErrUnavailable when ONNX
// Runtime cannot be used in this process.
func NewLSTMPredictorV3(modelPath string) (*LSTMPredictorV3, error) {
	model, err := onnxinfer.Load(modelPath)
	if err != nil {
		return nil, fmt.Errorf("failed to load internet bandwidth model: %w", err)
	}

	return &LSTMPredictorV3{
		model:           model,
		modelPath:       modelPath,
		modelVersion:    "v3.0-internet",
		loadTime:        time.Now(),
		sequenceLength:  60, // Longer for internet variability
		featureCount:    5,
		outputCount:     4,
		predictions:     make([]prediction.PredictionRecord, 0, 1000),
		recentErrors:    make([]float64, 0, 50),
		confidenceDecay: 0.95,
		minConfidence:   0.40, // Lower minimum for internet
		targetAccuracy:  0.70, // 70% target for internet
	}, nil
}

// Predict generates bandwidth predictions from historical network samples
// Requires 60 timesteps for internet mode (vs 10 for datacenter)
func (p *LSTMPredictorV3) Predict(history []prediction.NetworkSample) (*prediction.BandwidthPrediction, error) {
	if len(history) < p.sequenceLength {
		return nil, fmt.Errorf("insufficient history: need %d samples, got %d",
			p.sequenceLength, len(history))
	}

	startTime := time.Now()

	p.mu.RLock()
	model := p.model
	p.mu.RUnlock()

	input := p.prepareInput(history)
	output, _, err := model.Run(input, []int64{1, int64(p.sequenceLength), int64(p.featureCount)})
	if err != nil {
		return nil, fmt.Errorf("inference failed: %w", err)
	}

	pred, err := p.parseOutput(output)
	if err != nil {
		return nil, fmt.Errorf("failed to parse output: %w", err)
	}

	// Calculate inference time
	inferenceTime := time.Since(startTime)

	// Update metrics
	p.mu.Lock()
	p.inferenceCount++
	p.totalLatency += inferenceTime

	// Store prediction record
	record := prediction.PredictionRecord{
		Timestamp:       time.Now(),
		Predicted:       *pred,
		InferenceTimeMs: float64(inferenceTime.Microseconds()) / 1000.0,
	}
	p.predictions = append(p.predictions, record)
	if len(p.predictions) > 1000 {
		p.predictions = p.predictions[1:]
	}
	p.mu.Unlock()

	return pred, nil
}

// prepareInput lays out the last 60 samples as a row-major [1, 60, 5]
// tensor of features normalised for internet conditions.
func (p *LSTMPredictorV3) prepareInput(history []prediction.NetworkSample) []float32 {
	inputData := make([]float32, p.sequenceLength*p.featureCount)
	startIdx := len(history) - p.sequenceLength

	for i := range p.sequenceLength {
		sample := history[startIdx+i]
		baseIdx := i * p.featureCount

		inputData[baseIdx+0] = float32(sample.BandwidthMbps / v3BandwidthScaleMbps)
		inputData[baseIdx+1] = float32(sample.LatencyMs / v3LatencyScaleMs)
		inputData[baseIdx+2] = float32(sample.PacketLoss / v3PacketLossScale)
		inputData[baseIdx+3] = float32(sample.JitterMs / v3JitterScaleMs)
		inputData[baseIdx+4] = float32(sample.TimeOfDay) / 24.0
	}

	return inputData
}

// parseOutput denormalises the model's [bandwidth, latency, loss, jitter]
// output into a prediction, clamping each value to its valid range.
func (p *LSTMPredictorV3) parseOutput(output []float32) (*prediction.BandwidthPrediction, error) {
	if len(output) < p.outputCount {
		return nil, fmt.Errorf("model returned %d values, want %d", len(output), p.outputCount)
	}

	pred := &prediction.BandwidthPrediction{
		PredictedBandwidthMbps: math.Max(0, float64(output[0])*v3BandwidthScaleMbps),
		PredictedLatencyMs:     math.Max(0, float64(output[1])*v3LatencyScaleMs),
		PredictedPacketLoss:    math.Min(1, math.Max(0, float64(output[2])*v3PacketLossScale)),
		PredictedJitterMs:      math.Max(0, float64(output[3])*v3JitterScaleMs),
		ValidUntil:             time.Now().Add(15 * time.Minute),
	}

	// Calculate confidence based on prediction variance and recent accuracy
	pred.Confidence = p.calculateConfidenceV3(pred)

	return pred, nil
}

// calculateConfidenceV3 estimates prediction confidence for internet scenarios
// Uses adaptive confidence based on recent prediction errors
func (p *LSTMPredictorV3) calculateConfidenceV3(pred *prediction.BandwidthPrediction) float64 {
	p.mu.RLock()
	defer p.mu.RUnlock()

	// Start with base confidence for internet (70%)
	baseConfidence := p.targetAccuracy

	if len(p.predictions) < 5 {
		// Not enough history, use base confidence
		return baseConfidence
	}

	// Calculate recent prediction accuracy
	recentPredictions := p.predictions
	if len(recentPredictions) > 20 {
		recentPredictions = recentPredictions[len(recentPredictions)-20:]
	}

	var totalError float64
	var errorCount int

	for _, rec := range recentPredictions {
		if rec.Actual != nil {
			totalError += rec.Error
			errorCount++
		}
	}

	if errorCount == 0 {
		return baseConfidence
	}

	avgError := totalError / float64(errorCount)

	// Adjust confidence based on recent accuracy
	// Lower error = higher confidence (up to target)
	// Higher error = lower confidence (down to minimum)
	confidenceAdjustment := 1.0 - (avgError * 2.0) // avgError is 0-0.5 typically

	adjustedConfidence := baseConfidence * confidenceAdjustment

	// Clamp to reasonable range for internet
	adjustedConfidence = math.Max(p.minConfidence, math.Min(p.targetAccuracy, adjustedConfidence))

	return adjustedConfidence
}

// UpdateActual updates prediction record with actual values for accuracy tracking
func (p *LSTMPredictorV3) UpdateActual(timestamp time.Time, actual prediction.NetworkSample) {
	p.mu.Lock()
	defer p.mu.Unlock()

	// Find matching prediction within time window
	for i := len(p.predictions) - 1; i >= 0; i-- {
		pred := &p.predictions[i]
		timeDiff := timestamp.Sub(pred.Timestamp).Abs()

		// Match predictions within 1 minute window
		if timeDiff < time.Minute && pred.Actual == nil {
			pred.Actual = &actual

			// Calculate prediction error (normalized)
			bandwidthError := math.Abs(pred.Predicted.PredictedBandwidthMbps-actual.BandwidthMbps) /
				math.Max(actual.BandwidthMbps, 1.0)
			latencyError := math.Abs(pred.Predicted.PredictedLatencyMs-actual.LatencyMs) /
				math.Max(actual.LatencyMs, 1.0)

			pred.Error = (bandwidthError + latencyError) / 2.0

			// Update recent errors for adaptive confidence
			p.recentErrors = append(p.recentErrors, pred.Error)
			if len(p.recentErrors) > 50 {
				p.recentErrors = p.recentErrors[1:]
			}

			break
		}
	}
}

// GetMetrics returns predictor performance metrics
func (p *LSTMPredictorV3) GetMetrics() prediction.PredictorMetrics {
	p.mu.RLock()
	defer p.mu.RUnlock()

	avgLatency := time.Duration(0)
	if p.inferenceCount > 0 {
		avgLatency = p.totalLatency / time.Duration(p.inferenceCount)
	}

	// Calculate accuracy metrics
	var totalError, maxError float64
	var errorCount int
	for _, pred := range p.predictions {
		if pred.Actual != nil {
			totalError += pred.Error
			if pred.Error > maxError {
				maxError = pred.Error
			}
			errorCount++
		}
	}

	avgError := 0.0
	if errorCount > 0 {
		avgError = totalError / float64(errorCount)
	}

	accuracy := 1.0 - avgError
	// Ensure accuracy meets internet target (70%)
	if accuracy < p.targetAccuracy {
		// Log degraded performance
		// TODO: Add structured logging
	}

	return prediction.PredictorMetrics{
		ModelVersion:       p.modelVersion,
		LoadTime:           p.loadTime,
		InferenceCount:     p.inferenceCount,
		AvgInferenceMs:     float64(avgLatency.Microseconds()) / 1000.0,
		AvgPredictionError: avgError,
		MaxPredictionError: maxError,
		Accuracy:           accuracy,
	}
}

// ReloadModel swaps in the ONNX model at modelPath. The old model stays in
// use when the new one cannot be loaded.
func (p *LSTMPredictorV3) ReloadModel(modelPath string) error {
	model, err := onnxinfer.Load(modelPath)
	if err != nil {
		return fmt.Errorf("failed to load new model: %w", err)
	}

	p.mu.Lock()
	old := p.model
	p.model = model
	p.modelPath = modelPath
	p.loadTime = time.Now()
	p.modelVersion = fmt.Sprintf("v3.0-internet-%d", time.Now().Unix())
	p.mu.Unlock()

	if old != nil {
		_ = old.Close() // waits for in-flight runs
	}
	return nil
}

// Close releases the model.
func (p *LSTMPredictorV3) Close() {
	p.mu.Lock()
	model := p.model
	p.mu.Unlock()

	if model != nil {
		_ = model.Close()
	}
}

// GetSequenceLength returns the required sequence length
func (p *LSTMPredictorV3) GetSequenceLength() int {
	return p.sequenceLength
}

// GetTargetAccuracy returns the target accuracy for internet mode
func (p *LSTMPredictorV3) GetTargetAccuracy() float64 {
	return p.targetAccuracy
}

// GetRecentAccuracy returns the recent prediction accuracy
func (p *LSTMPredictorV3) GetRecentAccuracy() float64 {
	metrics := p.GetMetrics()
	return metrics.Accuracy
}
