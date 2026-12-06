package prediction

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"net"
	"net/http"
	"os"
	"sort"
	"sync"
	"time"

	"github.com/prometheus/client_golang/prometheus"
	"github.com/prometheus/client_golang/prometheus/promauto"
)

// Predictive-bandwidth (PBA) network-condition gauges. Registered once at
// package load on Prometheus's default registry (served by the /metrics
// promhttp.Handler in dwcp/metrics/exporter.go), matching the package-level
// promauto convention used elsewhere (e.g. conflict/detector.go). Making them
// package-level singletons lets multiple DataCollectors be constructed without
// the duplicate-registration panic that per-instance promauto.NewGauge caused,
// while keeping the metrics visible on the default /metrics endpoint.
var (
	pbaBandwidthGauge = promauto.NewGauge(prometheus.GaugeOpts{
		Name: "dwcp_pba_current_bandwidth_mbps",
		Help: "Current measured bandwidth in Mbps",
	})
	pbaLatencyGauge = promauto.NewGauge(prometheus.GaugeOpts{
		Name: "dwcp_pba_current_latency_ms",
		Help: "Current measured latency in milliseconds",
	})
	pbaPacketLossGauge = promauto.NewGauge(prometheus.GaugeOpts{
		Name: "dwcp_pba_current_packet_loss_ratio",
		Help: "Current packet loss ratio (0-1)",
	})
	pbaJitterGauge = promauto.NewGauge(prometheus.GaugeOpts{
		Name: "dwcp_pba_current_jitter_ms",
		Help: "Current network jitter in milliseconds",
	})
	pbaSampleCountGauge = promauto.NewGauge(prometheus.GaugeOpts{
		Name: "dwcp_pba_sample_count",
		Help: "Number of collected network samples",
	})
)

// NetworkSample represents a single network measurement
type NetworkSample struct {
	Timestamp     time.Time `json:"timestamp"`
	BandwidthMbps float64   `json:"bandwidth_mbps"`
	LatencyMs     float64   `json:"latency_ms"`
	PacketLoss    float64   `json:"packet_loss"`
	JitterMs      float64   `json:"jitter_ms"`
	TimeOfDay     int       `json:"time_of_day"`
	DayOfWeek     int       `json:"day_of_week"`
	NodeID        string    `json:"node_id"`
	PeerID        string    `json:"peer_id"`
}

// DataCollector collects network metrics for training and prediction
type DataCollector struct {
	samples         []NetworkSample
	maxSamples      int
	collectInterval time.Duration
	mu              sync.RWMutex
	// Serializes periodic and final persistence operations.
	saveMu sync.Mutex
	loops  sync.WaitGroup
	ctx    context.Context
	cancel context.CancelFunc

	// Network measurement targets. probeTargets are "host:port" TCP endpoints
	// whose connect time is the latency sample; bandwidthURL, when set, is an
	// HTTP(S) URL whose body is downloaded (up to bandwidthProbeBytes) to
	// measure throughput. With no bandwidthURL, bandwidth is not measured and
	// samples carry 0.
	probeTargets []string
	probeTimeout time.Duration
	bandwidthURL string

	// Data persistence
	dataPath     string
	saveInterval time.Duration
	lastSave     time.Time

	// Prometheus metrics
	bandwidthGauge   prometheus.Gauge
	latencyGauge     prometheus.Gauge
	packetLossGauge  prometheus.Gauge
	jitterGauge      prometheus.Gauge
	sampleCountGauge prometheus.Gauge
}

// NewDataCollector creates a new data collector
func NewDataCollector(collectInterval time.Duration, maxSamples int) *DataCollector {
	ctx, cancel := context.WithCancel(context.Background())

	collector := &DataCollector{
		samples:         make([]NetworkSample, 0, maxSamples),
		maxSamples:      maxSamples,
		collectInterval: collectInterval,
		ctx:             ctx,
		cancel:          cancel,
		dataPath:        "/var/lib/novacron/dwcp/network_samples.jsonl",
		saveInterval:    5 * time.Minute,
		probeTargets: []string{
			"8.8.8.8:53",        // Google DNS over TCP
			"1.1.1.1:53",        // Cloudflare DNS over TCP
			"208.67.222.222:53", // OpenDNS over TCP
		},
		probeTimeout: 2 * time.Second,
	}

	// Initialize Prometheus metrics
	collector.initMetrics()

	return collector
}

// initMetrics wires the process-global PBA gauges into this collector. The
// gauges are package-level singletons registered once at package load, so
// constructing multiple DataCollectors no longer panics with "duplicate
// metrics collector registration" (the previous per-instance
// promauto.NewGauge calls bound to the global registry and collided).
func (c *DataCollector) initMetrics() {
	c.bandwidthGauge = pbaBandwidthGauge
	c.latencyGauge = pbaLatencyGauge
	c.packetLossGauge = pbaPacketLossGauge
	c.jitterGauge = pbaJitterGauge
	c.sampleCountGauge = pbaSampleCountGauge
}

// Start begins continuous metric collection
func (c *DataCollector) Start() {
	// Load historical data
	c.loadHistoricalData()

	// Start collection goroutine
	// Track both loops so Stop can wait for any in-flight collection or save.
	c.loops.Add(2)
	go func() {
		defer c.loops.Done()
		c.collectLoop()
	}()
	go func() {
		defer c.loops.Done()
		c.persistenceLoop()
	}()
}

// collectLoop continuously collects network metrics
func (c *DataCollector) collectLoop() {
	ticker := time.NewTicker(c.collectInterval)
	defer ticker.Stop()

	for {
		select {
		case <-c.ctx.Done():
			return
		case <-ticker.C:
			sample := c.collectSample()
			c.addSample(sample)
			c.updatePrometheus(sample)
		}
	}
}

// SetProbeTargets replaces the "host:port" TCP endpoints used for latency
// and loss probes. Call before Start.
func (c *DataCollector) SetProbeTargets(targets []string) {
	c.probeTargets = append([]string(nil), targets...)
}

// SetBandwidthURL sets the HTTP(S) URL downloaded to measure throughput; an
// empty URL disables bandwidth measurement. Call before Start.
func (c *DataCollector) SetBandwidthURL(url string) {
	c.bandwidthURL = url
}

// bandwidthProbeBytes caps how much of bandwidthURL one sample downloads.
const bandwidthProbeBytes = 8 << 20

// collectSample performs network measurements
func (c *DataCollector) collectSample() NetworkSample {
	now := time.Now()
	latency, loss := c.probeTargetsOnce()

	return NetworkSample{
		Timestamp:     now,
		BandwidthMbps: c.measureBandwidth(),
		LatencyMs:     latency,
		PacketLoss:    loss,
		JitterMs:      c.measureJitter(),
		TimeOfDay:     now.Hour(),
		DayOfWeek:     int(now.Weekday()),
		NodeID:        c.getNodeID(),
		PeerID:        c.bandwidthURL,
	}
}

// measureBandwidth downloads up to bandwidthProbeBytes from bandwidthURL and
// returns the observed throughput in Mbps. It returns 0 when no URL is
// configured or the download fails: an unmeasured sample is never invented.
func (c *DataCollector) measureBandwidth() float64 {
	if c.bandwidthURL == "" {
		return 0
	}
	ctx, cancel := context.WithTimeout(c.ctx, c.probeWindow())
	defer cancel()
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, c.bandwidthURL, nil)
	if err != nil {
		return 0
	}
	start := time.Now()
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		return 0
	}
	defer resp.Body.Close()
	if resp.StatusCode/100 != 2 {
		return 0
	}
	n, _ := io.Copy(io.Discard, io.LimitReader(resp.Body, bandwidthProbeBytes))
	elapsed := time.Since(start).Seconds()
	if n == 0 || elapsed <= 0 {
		return 0
	}
	return float64(n) * 8 / elapsed / 1e6
}

// probeWindow bounds one measurement so a sample finishes within the
// collection interval.
func (c *DataCollector) probeWindow() time.Duration {
	if c.collectInterval > 0 && c.collectInterval < c.probeTimeout {
		return c.collectInterval
	}
	return c.probeTimeout
}

// probeTargetsOnce dials every probe target concurrently over TCP. Latency
// is the median connect time of the targets that answered; loss is the
// fraction of targets that did not answer within the probe window (a
// connect-failure ratio, not ICMP packet loss). With no targets both are 0.
func (c *DataCollector) probeTargetsOnce() (latencyMs, loss float64) {
	if len(c.probeTargets) == 0 {
		return 0, 0
	}
	window := c.probeWindow()
	results := make([]float64, len(c.probeTargets))
	var wg sync.WaitGroup
	for i, target := range c.probeTargets {
		wg.Add(1)
		go func(i int, target string) {
			defer wg.Done()
			results[i] = c.pingHost(target, window)
		}(i, target)
	}
	wg.Wait()

	latencies := make([]float64, 0, len(results))
	for _, r := range results {
		if r >= 0 {
			latencies = append(latencies, r)
		}
	}
	loss = float64(len(results)-len(latencies)) / float64(len(results))
	return median(latencies), loss
}

// pingHost returns the TCP connect time to target ("host:port") in
// milliseconds, or -1 when the connection fails within timeout.
func (c *DataCollector) pingHost(target string, timeout time.Duration) float64 {
	dialer := net.Dialer{Timeout: timeout}
	start := time.Now()
	conn, err := dialer.DialContext(c.ctx, "tcp", target)
	if err != nil {
		return -1
	}
	elapsed := time.Since(start)
	conn.Close()
	return float64(elapsed.Microseconds()) / 1000
}

// measureJitter estimates network jitter as the standard deviation of recently
// observed latencies. It reads the existing sample history rather than taking
// 10 fresh probes with 100ms sleeps between them: the old approach blocked
// collectSample for ~1s every cycle, stalling the collect loop far beyond
// collectInterval (e.g. no sample completed within a 500ms window at a 100ms
// interval). Returns 0 until at least two latency samples exist.
func (c *DataCollector) measureJitter() float64 {
	c.mu.RLock()
	n := len(c.samples)
	const window = 10
	if n > window {
		n = window
	}
	latencies := make([]float64, 0, n)
	for i := len(c.samples) - n; i < len(c.samples); i++ {
		latencies = append(latencies, c.samples[i].LatencyMs)
	}
	c.mu.RUnlock()

	if len(latencies) < 2 {
		return 0
	}

	mean := average(latencies)
	var variance float64
	for _, lat := range latencies {
		variance += math.Pow(lat-mean, 2)
	}
	variance /= float64(len(latencies))

	return math.Sqrt(variance)
}

// addSample adds a new sample to the collection
func (c *DataCollector) addSample(sample NetworkSample) {
	c.mu.Lock()
	defer c.mu.Unlock()

	c.samples = append(c.samples, sample)
	if len(c.samples) > c.maxSamples {
		// Remove oldest samples
		c.samples = c.samples[len(c.samples)-c.maxSamples:]
	}
}

// GetRecentSamples returns the most recent n samples
func (c *DataCollector) GetRecentSamples(n int) []NetworkSample {
	c.mu.RLock()
	defer c.mu.RUnlock()

	if n > len(c.samples) {
		n = len(c.samples)
	}

	if n == 0 {
		return []NetworkSample{}
	}

	// Return copy of recent samples
	start := len(c.samples) - n
	result := make([]NetworkSample, n)
	copy(result, c.samples[start:])

	return result
}

// GetSamplesByTimeRange returns samples within a time range
func (c *DataCollector) GetSamplesByTimeRange(start, end time.Time) []NetworkSample {
	c.mu.RLock()
	defer c.mu.RUnlock()

	result := make([]NetworkSample, 0)
	for _, sample := range c.samples {
		if sample.Timestamp.After(start) && sample.Timestamp.Before(end) {
			result = append(result, sample)
		}
	}

	return result
}

// persistenceLoop periodically saves samples to disk
func (c *DataCollector) persistenceLoop() {
	ticker := time.NewTicker(c.saveInterval)
	defer ticker.Stop()

	for {
		select {
		case <-c.ctx.Done():
			// Stop waits for this loop before writing the final snapshot.
			return
		case <-ticker.C:
			c.saveData()
		}
	}
}

// saveData saves samples to disk
func (c *DataCollector) saveData() error {
	c.saveMu.Lock()
	defer c.saveMu.Unlock()

	c.mu.RLock()
	samples := make([]NetworkSample, len(c.samples))
	copy(samples, c.samples)
	c.mu.RUnlock()

	// Create directory if needed
	os.MkdirAll("/var/lib/novacron/dwcp", 0755)

	file, err := os.Create(c.dataPath)
	if err != nil {
		return fmt.Errorf("failed to create data file: %w", err)
	}
	defer file.Close()

	encoder := json.NewEncoder(file)
	for _, sample := range samples {
		if err := encoder.Encode(sample); err != nil {
			return fmt.Errorf("failed to encode sample: %w", err)
		}
	}

	c.lastSave = time.Now()
	return nil
}

// loadHistoricalData loads previous samples from disk
func (c *DataCollector) loadHistoricalData() error {
	file, err := os.Open(c.dataPath)
	if err != nil {
		if os.IsNotExist(err) {
			return nil // No historical data
		}
		return fmt.Errorf("failed to open data file: %w", err)
	}
	defer file.Close()

	c.mu.Lock()
	defer c.mu.Unlock()

	decoder := json.NewDecoder(file)
	for decoder.More() {
		var sample NetworkSample
		if err := decoder.Decode(&sample); err != nil {
			continue // Skip invalid samples
		}

		// Only load recent samples
		if time.Since(sample.Timestamp) < 30*24*time.Hour {
			c.samples = append(c.samples, sample)
		}
	}

	// Trim to max samples
	if len(c.samples) > c.maxSamples {
		c.samples = c.samples[len(c.samples)-c.maxSamples:]
	}

	return nil
}

// updatePrometheus updates Prometheus metrics
func (c *DataCollector) updatePrometheus(sample NetworkSample) {
	c.bandwidthGauge.Set(sample.BandwidthMbps)
	c.latencyGauge.Set(sample.LatencyMs)
	c.packetLossGauge.Set(sample.PacketLoss)
	c.jitterGauge.Set(sample.JitterMs)

	c.mu.RLock()
	count := len(c.samples)
	c.mu.RUnlock()
	c.sampleCountGauge.Set(float64(count))
}

// ExportForTraining exports samples in format suitable for ML training
func (c *DataCollector) ExportForTraining(outputPath string) error {
	c.mu.RLock()
	samples := make([]NetworkSample, len(c.samples))
	copy(samples, c.samples)
	c.mu.RUnlock()

	file, err := os.Create(outputPath)
	if err != nil {
		return fmt.Errorf("failed to create export file: %w", err)
	}
	defer file.Close()

	// Write CSV header
	fmt.Fprintln(file, "timestamp,bandwidth_mbps,latency_ms,packet_loss,jitter_ms,time_of_day,day_of_week")

	// Write samples
	for _, sample := range samples {
		fmt.Fprintf(file, "%d,%f,%f,%f,%f,%d,%d\n",
			sample.Timestamp.Unix(),
			sample.BandwidthMbps,
			sample.LatencyMs,
			sample.PacketLoss,
			sample.JitterMs,
			sample.TimeOfDay,
			sample.DayOfWeek,
		)
	}

	return nil
}

// Stop stops the data collector
func (c *DataCollector) Stop() {
	c.cancel()
	c.loops.Wait()
	_ = c.saveData()
}

// getNodeID returns the current node identifier
func (c *DataCollector) getNodeID() string {
	hostname, _ := os.Hostname()
	return hostname
}

// Helper functions

func median(values []float64) float64 {
	if len(values) == 0 {
		return 0
	}
	sorted := append([]float64(nil), values...)
	sort.Float64s(sorted)
	mid := len(sorted) / 2
	if len(sorted)%2 == 1 {
		return sorted[mid]
	}
	return (sorted[mid-1] + sorted[mid]) / 2
}

func average(values []float64) float64 {
	if len(values) == 0 {
		return 0
	}

	sum := 0.0
	for _, v := range values {
		sum += v
	}
	return sum / float64(len(values))
}

// GetStatistics returns statistical summary of collected data
func (c *DataCollector) GetStatistics() DataStatistics {
	c.mu.RLock()
	defer c.mu.RUnlock()

	if len(c.samples) == 0 {
		return DataStatistics{}
	}

	stats := DataStatistics{
		SampleCount: len(c.samples),
		TimeRange: TimeRange{
			Start: c.samples[0].Timestamp,
			End:   c.samples[len(c.samples)-1].Timestamp,
		},
	}

	// Calculate statistics
	for _, sample := range c.samples {
		stats.AvgBandwidth += sample.BandwidthMbps
		stats.AvgLatency += sample.LatencyMs
		stats.AvgPacketLoss += sample.PacketLoss
		stats.AvgJitter += sample.JitterMs

		// Track min/max
		if sample.BandwidthMbps > stats.MaxBandwidth {
			stats.MaxBandwidth = sample.BandwidthMbps
		}
		if stats.MinBandwidth == 0 || sample.BandwidthMbps < stats.MinBandwidth {
			stats.MinBandwidth = sample.BandwidthMbps
		}
	}

	// Calculate averages
	n := float64(len(c.samples))
	stats.AvgBandwidth /= n
	stats.AvgLatency /= n
	stats.AvgPacketLoss /= n
	stats.AvgJitter /= n

	return stats
}

// DataStatistics contains statistical summary of collected data
type DataStatistics struct {
	SampleCount   int
	TimeRange     TimeRange
	AvgBandwidth  float64
	MinBandwidth  float64
	MaxBandwidth  float64
	AvgLatency    float64
	AvgPacketLoss float64
	AvgJitter     float64
}

// TimeRange represents a time period
type TimeRange struct {
	Start time.Time
	End   time.Time
}
