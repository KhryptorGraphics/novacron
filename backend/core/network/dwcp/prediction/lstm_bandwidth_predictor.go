package prediction

import (
	"fmt"
	"math"
	"sync"
	"time"

	"github.com/khryptorgraphics/novacron/backend/core/network/dwcp/onnxinfer"
)

// Normalisation ranges shared by the model's inputs and outputs
// (models/model_metadata.json: features and targets).
const (
	v1BandwidthScaleMbps = 1000.0
	v1LatencyScaleMs     = 100.0
	v1JitterScaleMs      = 50.0
)

// LSTMPredictor handles LSTM-based bandwidth prediction using ONNX runtime
type LSTMPredictor struct {
	model        *onnxinfer.Model
	modelPath    string
	modelVersion string
	loadTime     time.Time
	mu           sync.RWMutex

	// Model parameters
	sequenceLength int
	featureCount   int
	outputCount    int

	// Performance metrics
	inferenceCount uint64
	totalLatency   time.Duration
	predictions    []PredictionRecord
}

// PredictionRecord stores prediction history for analysis
type PredictionRecord struct {
	Timestamp       time.Time
	Predicted       BandwidthPrediction
	Actual          *NetworkSample
	Error           float64
	InferenceTimeMs float64
}

// NewLSTMPredictor loads the datacenter LSTM model (input [1,10,6], output
// [1,4]). It fails with an error wrapping onnxinfer.ErrUnavailable when ONNX
// Runtime cannot be used in this process.
func NewLSTMPredictor(modelPath string) (*LSTMPredictor, error) {
	model, err := onnxinfer.Load(modelPath)
	if err != nil {
		return nil, fmt.Errorf("failed to load bandwidth model: %w", err)
	}

	return &LSTMPredictor{
		model:          model,
		modelPath:      modelPath,
		modelVersion:   "v1.0",
		loadTime:       time.Now(),
		sequenceLength: 10,
		featureCount:   6,
		outputCount:    4,
		predictions:    make([]PredictionRecord, 0, 1000),
	}, nil
}

// Predict generates bandwidth predictions from historical network samples
func (p *LSTMPredictor) Predict(history []NetworkSample) (*BandwidthPrediction, error) {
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

	prediction, err := p.parseOutput(output)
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
	record := PredictionRecord{
		Timestamp:       time.Now(),
		Predicted:       *prediction,
		InferenceTimeMs: float64(inferenceTime.Microseconds()) / 1000.0,
	}
	p.predictions = append(p.predictions, record)
	if len(p.predictions) > 1000 {
		p.predictions = p.predictions[1:]
	}
	p.mu.Unlock()

	return prediction, nil
}

// prepareInput lays out the last sequenceLength samples as a row-major
// [1, sequenceLength, featureCount] tensor of normalised features.
func (p *LSTMPredictor) prepareInput(history []NetworkSample) []float32 {
	inputData := make([]float32, p.sequenceLength*p.featureCount)
	startIdx := len(history) - p.sequenceLength

	for i := range p.sequenceLength {
		sample := history[startIdx+i]
		baseIdx := i * p.featureCount

		inputData[baseIdx+0] = float32(sample.BandwidthMbps / v1BandwidthScaleMbps)
		inputData[baseIdx+1] = float32(sample.LatencyMs / v1LatencyScaleMs)
		inputData[baseIdx+2] = float32(sample.PacketLoss) // already 0-1
		inputData[baseIdx+3] = float32(sample.JitterMs / v1JitterScaleMs)
		inputData[baseIdx+4] = float32(sample.TimeOfDay) / 24.0
		inputData[baseIdx+5] = float32(sample.DayOfWeek) / 7.0
	}

	return inputData
}

// parseOutput denormalises the model's [bandwidth, latency, loss, jitter]
// output into a prediction, clamping each value to its valid range.
func (p *LSTMPredictor) parseOutput(output []float32) (*BandwidthPrediction, error) {
	if len(output) < p.outputCount {
		return nil, fmt.Errorf("model returned %d values, want %d", len(output), p.outputCount)
	}

	prediction := &BandwidthPrediction{
		PredictedBandwidthMbps: math.Max(0, float64(output[0])*v1BandwidthScaleMbps),
		PredictedLatencyMs:     math.Max(0, float64(output[1])*v1LatencyScaleMs),
		PredictedPacketLoss:    math.Min(1, math.Max(0, float64(output[2]))),
		PredictedJitterMs:      math.Max(0, float64(output[3])*v1JitterScaleMs),
		ValidUntil:             time.Now().Add(15 * time.Minute),
	}

	// Calculate confidence based on prediction variance
	prediction.Confidence = p.calculateConfidence(prediction)

	return prediction, nil
}

// calculateConfidence estimates prediction confidence
func (p *LSTMPredictor) calculateConfidence(pred *BandwidthPrediction) float64 {
	p.mu.RLock()
	defer p.mu.RUnlock()

	if len(p.predictions) < 10 {
		return 0.5 // Default confidence for new model
	}

	// Calculate recent prediction accuracy
	recentErrors := make([]float64, 0)
	for i := len(p.predictions) - 1; i >= 0 && len(recentErrors) < 20; i-- {
		if p.predictions[i].Actual != nil {
			recentErrors = append(recentErrors, p.predictions[i].Error)
		}
	}

	if len(recentErrors) == 0 {
		return 0.5
	}

	// Calculate mean absolute error
	var totalError float64
	for _, err := range recentErrors {
		totalError += math.Abs(err)
	}
	avgError := totalError / float64(len(recentErrors))

	// Convert error to confidence (lower error = higher confidence)
	confidence := math.Max(0.0, math.Min(1.0, 1.0-(avgError/0.2)))

	return confidence
}

// UpdateActual updates prediction record with actual values for accuracy tracking
func (p *LSTMPredictor) UpdateActual(timestamp time.Time, actual NetworkSample) {
	p.mu.Lock()
	defer p.mu.Unlock()

	// Find matching prediction
	for i := len(p.predictions) - 1; i >= 0; i-- {
		pred := &p.predictions[i]
		if pred.Timestamp.Before(timestamp) && pred.Actual == nil {
			pred.Actual = &actual

			// Calculate prediction error (normalized). The floor of 1 keeps an
			// idle link (0 Mbps / 0 ms) from producing an infinite error.
			bandwidthError := math.Abs(pred.Predicted.PredictedBandwidthMbps-actual.BandwidthMbps) /
				math.Max(actual.BandwidthMbps, 1.0)
			latencyError := math.Abs(pred.Predicted.PredictedLatencyMs-actual.LatencyMs) /
				math.Max(actual.LatencyMs, 1.0)

			pred.Error = (bandwidthError + latencyError) / 2.0
			break
		}
	}
}

// GetMetrics returns predictor performance metrics
func (p *LSTMPredictor) GetMetrics() PredictorMetrics {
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

	return PredictorMetrics{
		ModelVersion:       p.modelVersion,
		LoadTime:           p.loadTime,
		InferenceCount:     p.inferenceCount,
		AvgInferenceMs:     float64(avgLatency.Microseconds()) / 1000.0,
		AvgPredictionError: avgError,
		MaxPredictionError: maxError,
		Accuracy:           1.0 - avgError,
	}
}

// ReloadModel swaps in the ONNX model at modelPath. The old model stays in
// use when the new one cannot be loaded.
func (p *LSTMPredictor) ReloadModel(modelPath string) error {
	model, err := onnxinfer.Load(modelPath)
	if err != nil {
		return fmt.Errorf("failed to load new model: %w", err)
	}

	p.mu.Lock()
	old := p.model
	p.model = model
	p.modelPath = modelPath
	p.loadTime = time.Now()
	p.modelVersion = fmt.Sprintf("v%d", time.Now().Unix())
	p.mu.Unlock()

	if old != nil {
		_ = old.Close() // waits for in-flight runs
	}
	return nil
}

// Close releases the model. The process-wide ONNX Runtime environment stays
// up because other predictors share it.
func (p *LSTMPredictor) Close() {
	p.mu.Lock()
	model := p.model
	p.mu.Unlock()

	if model != nil {
		_ = model.Close()
	}
}

// PredictorMetrics contains performance metrics for the predictor
type PredictorMetrics struct {
	ModelVersion       string
	LoadTime           time.Time
	InferenceCount     uint64
	AvgInferenceMs     float64
	AvgPredictionError float64
	MaxPredictionError float64
	Accuracy           float64
}
