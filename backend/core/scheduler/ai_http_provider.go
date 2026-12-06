package scheduler

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"net/http"
	"net/url"
	"time"
)

// ErrAICapabilityUnsupported is returned, without any HTTP call, for AIProvider
// methods the ai-engine has no model for. SafeAIProvider falls back at once.
var ErrAICapabilityUnsupported = errors.New("not supported by ai-engine")

// ai-engine routes (ai-engine/ai_engine/api/main.py).
const (
	aiEngineAnomalyDetectPath  = "/api/v1/anomaly/detect"
	aiEngineOptimizeSinglePath = "/api/v1/resource/optimize-single"
	aiEngineAPIKeyHeader       = "X-API-Key"
	aiEngineMaxResponseBytes   = 4 << 20
)

// aiEngineStatusError is a non-200 reply from the ai-engine.
type aiEngineStatusError struct {
	Status int
	Detail string
}

func (e *aiEngineStatusError) Error() string {
	if e.Detail != "" {
		return fmt.Sprintf("AI engine returned status %d: %s", e.Status, e.Detail)
	}
	return fmt.Sprintf("AI engine returned status %d", e.Status)
}

// retryable reports whether another attempt can change the outcome: server
// faults and throttling can, client errors and 503 (no trained model loaded)
// cannot.
func (e *aiEngineStatusError) retryable() bool {
	if e.Status == http.StatusServiceUnavailable {
		return false
	}
	return e.Status >= 500 || e.Status == http.StatusTooManyRequests
}

// HTTPAIProvider implements AIProvider against the NovaCron ai-engine.
type HTTPAIProvider struct {
	baseURL    string
	apiKey     string
	httpClient *http.Client
	maxRetries int
	// backoff returns the wait before retry attempt n (n >= 1).
	backoff func(attempt int) time.Duration
}

// NewHTTPAIProvider creates a new HTTP-based AI provider.
func NewHTTPAIProvider(baseURL string, timeout time.Duration, maxRetries int) *HTTPAIProvider {
	if maxRetries < 0 {
		maxRetries = 0
	}
	return &HTTPAIProvider{
		baseURL:    baseURL,
		httpClient: &http.Client{Timeout: timeout},
		maxRetries: maxRetries,
		backoff: func(attempt int) time.Duration {
			return time.Duration(math.Pow(2, float64(attempt))) * time.Second
		},
	}
}

// SetAPIKey sets the key sent as X-API-Key on every request.
func (p *HTTPAIProvider) SetAPIKey(key string) { p.apiKey = key }

// PredictResourceDemand: the ai-engine has no demand-forecast model.
func (p *HTTPAIProvider) PredictResourceDemand(nodeID string, resourceType ResourceType, horizonMinutes int) ([]float64, float64, error) {
	return nil, 0, fmt.Errorf("resource demand prediction: %w", ErrAICapabilityUnsupported)
}

// OptimizePerformance: the ai-engine has no cluster performance model.
func (p *HTTPAIProvider) OptimizePerformance(clusterData map[string]interface{}, goals []string) (map[string]interface{}, error) {
	return nil, fmt.Errorf("performance optimization: %w", ErrAICapabilityUnsupported)
}

// AnalyzeWorkload: the ai-engine has no workload-pattern model.
func (p *HTTPAIProvider) AnalyzeWorkload(vmID string, workloadData []map[string]interface{}) (map[string]interface{}, error) {
	return nil, fmt.Errorf("workload analysis: %w", ErrAICapabilityUnsupported)
}

// OptimizeMigration: the ai-engine has no migration model.
func (p *HTTPAIProvider) OptimizeMigration(vmID string, sourceHost string, targetHosts []string, vmMetrics map[string]float64) (map[string]interface{}, error) {
	return nil, fmt.Errorf("migration optimization: %w", ErrAICapabilityUnsupported)
}

// OptimizeBandwidth: the ai-engine has no bandwidth model.
func (p *HTTPAIProvider) OptimizeBandwidth(networkID string, trafficData []map[string]interface{}, qosRequirements map[string]float64) (map[string]interface{}, error) {
	return nil, fmt.Errorf("bandwidth optimization: %w", ErrAICapabilityUnsupported)
}

// DetectAnomalies calls POST /api/v1/anomaly/detect with the metrics as model
// features. The engine's model knows cpu_utilization, memory_utilization,
// disk_utilization, network_rx_bytes, network_tx_bytes, error_rate,
// failed_login_attempts and suspicious_network_connections.
func (p *HTTPAIProvider) DetectAnomalies(metrics map[string]float64) (bool, float64, []string, error) {
	features := make(map[string]float64, len(metrics))
	for k, v := range metrics {
		features[k] = v
	}
	body := map[string]interface{}{
		"request_id": "sched-" + generateID(),
		"features":   features,
	}
	response, err := p.makeRequest(http.MethodPost, aiEngineAnomalyDetectPath, body)
	if err != nil {
		return false, 0, nil, err
	}

	var result struct {
		Prediction json.Number `json:"prediction"`
		Metadata   struct {
			AnomalyScore float64  `json:"anomaly_score"`
			AnomalyTypes []string `json:"anomaly_types"`
		} `json:"metadata"`
	}
	dec := json.NewDecoder(bytes.NewReader(response))
	dec.UseNumber()
	if err := dec.Decode(&result); err != nil {
		return false, 0, nil, fmt.Errorf("decode anomaly response: %w", err)
	}
	pred, err := result.Prediction.Float64()
	if err != nil {
		return false, 0, nil, fmt.Errorf("anomaly response prediction %q: %w", result.Prediction, err)
	}
	return pred == 1, result.Metadata.AnomalyScore, result.Metadata.AnomalyTypes, nil
}

// scalingWorkloadKeys maps currentResources keys onto the ai-engine's flat
// workload fields. Absent keys are omitted so the engine applies its defaults.
var scalingWorkloadKeys = []struct{ field, primary, alias string }{
	{"cpu_cores", "cpu_cores", ""},
	{"memory_gb", "memory_gb", ""},
	{"storage_gb", "storage_gb", ""},
	{"cpu_utilization", "cpu_utilization", "cpu_usage"},
	{"memory_utilization", "memory_utilization", "memory_usage"},
	{"storage_utilization", "storage_utilization", "storage_usage"},
	{"cost_per_hour", "cost_per_hour", ""},
}

// GetScalingRecommendations calls POST /api/v1/resource/optimize-single with
// the VM as one workload and returns the engine's recommendation, or none.
func (p *HTTPAIProvider) GetScalingRecommendations(vmID string, currentResources map[string]float64, historicalData []map[string]interface{}) ([]map[string]interface{}, error) {
	workload := map[string]interface{}{
		"workload_id":   vmID,
		"workload_type": "general",
	}
	for _, k := range scalingWorkloadKeys {
		if v, ok := currentResources[k.primary]; ok {
			workload[k.field] = v
		} else if k.alias != "" {
			if v, ok := currentResources[k.alias]; ok {
				workload[k.field] = v
			}
		}
	}

	response, err := p.makeRequest(http.MethodPost, aiEngineOptimizeSinglePath+"?objective=balanced", workload)
	if err != nil {
		return nil, err
	}

	var result struct {
		Recommendation map[string]interface{} `json:"recommendation"`
	}
	if err := json.Unmarshal(response, &result); err != nil {
		return nil, fmt.Errorf("decode scaling response: %w", err)
	}
	if result.Recommendation == nil {
		return []map[string]interface{}{}, nil
	}
	return []map[string]interface{}{result.Recommendation}, nil
}

// makeRequest sends one JSON request, retrying transport errors, 5xx (except
// 503) and 429 with exponential backoff. 4xx and 503 fail immediately.
func (p *HTTPAIProvider) makeRequest(method, endpoint string, data interface{}) ([]byte, error) {
	requestBytes, err := json.Marshal(data)
	if err != nil {
		return nil, fmt.Errorf("failed to marshal request data: %w", err)
	}
	target := trimTrailingSlash(p.baseURL) + endpoint
	if _, err := url.Parse(target); err != nil {
		return nil, fmt.Errorf("invalid AI engine URL: %w", err)
	}

	var lastErr error
	for attempt := 0; attempt <= p.maxRetries; attempt++ {
		if attempt > 0 && p.backoff != nil {
			time.Sleep(p.backoff(attempt))
		}
		body, err := p.doOnce(method, target, requestBytes)
		if err == nil {
			return body, nil
		}
		lastErr = err
		var se *aiEngineStatusError
		if errors.As(err, &se) && !se.retryable() {
			return nil, err
		}
	}
	return nil, fmt.Errorf("AI request failed after %d retries: %w", p.maxRetries, lastErr)
}

func (p *HTTPAIProvider) doOnce(method, target string, payload []byte) ([]byte, error) {
	req, err := http.NewRequest(method, target, bytes.NewReader(payload))
	if err != nil {
		return nil, err
	}
	req.Header.Set("Content-Type", "application/json")
	if p.apiKey != "" {
		req.Header.Set(aiEngineAPIKeyHeader, p.apiKey)
	}
	resp, err := p.httpClient.Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()

	body, err := io.ReadAll(io.LimitReader(resp.Body, aiEngineMaxResponseBytes))
	if err != nil {
		return nil, err
	}
	if resp.StatusCode != http.StatusOK {
		var detail struct {
			Detail interface{} `json:"detail"`
		}
		se := &aiEngineStatusError{Status: resp.StatusCode}
		if json.Unmarshal(body, &detail) == nil && detail.Detail != nil {
			if s, ok := detail.Detail.(string); ok {
				se.Detail = s
			} else if b, err := json.Marshal(detail.Detail); err == nil {
				se.Detail = string(b)
			}
		}
		return nil, se
	}
	return body, nil
}

func trimTrailingSlash(s string) string {
	for len(s) > 0 && s[len(s)-1] == '/' {
		s = s[:len(s)-1]
	}
	return s
}
