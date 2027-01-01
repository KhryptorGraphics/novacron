package autoscaling

import (
	"context"
	"errors"
	"fmt"
	"sync"
	"time"

	"github.com/khryptorgraphics/novacron/backend/core/orchestration/events"
	"github.com/sirupsen/logrus"
)

var (
	// ErrInvalidThresholds reports scaling thresholds that cannot work.
	ErrInvalidThresholds = errors.New("invalid scaling thresholds")
	// ErrTargetNotFound reports a target ID that is not registered.
	ErrTargetNotFound = errors.New("target not found")
)

// DefaultAutoScaler implements the AutoScaler interface
type DefaultAutoScaler struct {
	mu               sync.RWMutex
	logger           *logrus.Logger
	metricsCollector MetricsCollector
	predictor        Predictor
	decisionEngine   ScalingDecisionEngine
	eventBus         events.EventBus

	// Configuration
	monitoringInterval time.Duration
	predictionHorizon  int // minutes

	// State
	running   bool
	startedAt time.Time // when monitoring last started
	ctx       context.Context
	cancel    context.CancelFunc
	targets   map[string]*AutoScalerTarget // targetID -> target config

	// Metrics
	decisionsCount   uint64
	predictionsCount uint64
	lastDecisionTime time.Time
}

// AutoScalerTarget represents a target for auto-scaling
type AutoScalerTarget struct {
	ID         string                 `json:"id"`
	Type       string                 `json:"type"`
	Enabled    bool                   `json:"enabled"`
	Thresholds *ScalingThresholds     `json:"thresholds"`
	Metadata   map[string]interface{} `json:"metadata,omitempty"`
	CreatedAt  time.Time              `json:"created_at"`
	UpdatedAt  time.Time              `json:"updated_at"`
}

// NewDefaultAutoScaler creates a new auto-scaler
func NewDefaultAutoScaler(logger *logrus.Logger, eventBus events.EventBus) *DefaultAutoScaler {
	ctx, cancel := context.WithCancel(context.Background())

	return &DefaultAutoScaler{
		logger:             logger,
		eventBus:           eventBus,
		metricsCollector:   NewDefaultMetricsCollector(logger),
		predictor:          NewTrendPredictor(),
		decisionEngine:     NewDefaultScalingDecisionEngine(logger),
		monitoringInterval: 30 * time.Second,
		predictionHorizon:  30, // 30 minutes
		ctx:                ctx,
		cancel:             cancel,
		targets:            make(map[string]*AutoScalerTarget),
	}
}

// SetMetricsSource installs the measured sample used by collection and decisions.
func (as *DefaultAutoScaler) SetMetricsSource(source MetricsSource) error {
	collector, ok := as.metricsCollector.(*DefaultMetricsCollector)
	if !ok {
		return fmt.Errorf("auto-scaler metrics collector does not accept a source")
	}
	collector.SetSource(source)
	return nil
}

// StartMonitoring begins monitoring and prediction
func (as *DefaultAutoScaler) StartMonitoring() error {
	as.mu.Lock()
	defer as.mu.Unlock()

	if as.running {
		return fmt.Errorf("auto-scaler is already running")
	}

	as.logger.Info("Starting auto-scaler monitoring")

	// Start metrics collection
	if err := as.metricsCollector.StartCollection(); err != nil {
		return fmt.Errorf("failed to start metrics collection: %w", err)
	}

	// Subscribe to metrics updates
	if err := as.metricsCollector.Subscribe(as); err != nil {
		return fmt.Errorf("failed to subscribe to metrics: %w", err)
	}

	// Start monitoring loop
	as.running = true
	as.startedAt = time.Now()
	go as.monitoringLoop()

	as.logger.WithFields(logrus.Fields{
		"monitoring_interval": as.monitoringInterval,
		"prediction_horizon":  as.predictionHorizon,
		"targets_count":       len(as.targets),
	}).Info("Auto-scaler monitoring started")

	return nil
}

// StopMonitoring stops all monitoring activities
func (as *DefaultAutoScaler) StopMonitoring() error {
	as.mu.Lock()
	defer as.mu.Unlock()

	if !as.running {
		return fmt.Errorf("auto-scaler is not running")
	}

	as.logger.Info("Stopping auto-scaler monitoring")

	// Cancel context to stop all goroutines
	as.cancel()

	// Stop metrics collection
	if err := as.metricsCollector.StopCollection(); err != nil {
		as.logger.WithError(err).Error("Error stopping metrics collection")
	}

	as.running = false
	as.logger.Info("Auto-scaler monitoring stopped")

	return nil
}

// GetScalingDecision recommends a scaling action for a target. Nothing is
// scaled: there is no actuator. The samples behind it are those of the metrics
// source (the host the autoscaler runs on), whatever the target is.
func (as *DefaultAutoScaler) GetScalingDecision(targetID string) (*ScalingDecision, error) {
	target, exists := as.target(targetID)
	if !exists {
		return nil, fmt.Errorf("%w: %s", ErrTargetNotFound, targetID)
	}

	if !target.Enabled {
		return &ScalingDecision{
			RecommendationOnly: true,
			TargetID:           targetID,
			DecisionTime:       time.Now(),
			Action:             ScalingActionNoAction,
			Reason:             "Auto-scaling disabled for this target",
			Confidence:         1.0,
		}, nil
	}

	// Get current metrics
	currentMetrics, err := as.metricsCollector.CollectMetrics()
	if err != nil {
		return nil, fmt.Errorf("failed to collect current metrics: %w", err)
	}

	prediction, forecastErr := as.predict(currentMetrics, targetID, as.predictionHorizon)
	if forecastErr != nil {
		as.logger.WithError(forecastErr).Debug("No forecast, deciding from current metrics")
	}

	// A copy labelled with the target keeps cooldown and replicas per target;
	// the collected sample stays as the history stores it.
	sample := *currentMetrics
	sample.TargetID = targetID

	decision, err := as.decisionEngine.MakeDecision(prediction, &sample, target.Thresholds)
	if err != nil {
		return nil, fmt.Errorf("failed to make scaling decision: %w", err)
	}
	if forecastErr != nil {
		decision.Reason += "; from current values only, no forecast: " + forecastErr.Error()
	}

	// Update metrics
	as.mu.Lock()
	as.decisionsCount++
	as.lastDecisionTime = time.Now()
	as.mu.Unlock()

	// Publish scaling decision event
	if err := as.publishScalingEvent(EventTypeScalingDecisionMade, targetID, decision, prediction); err != nil {
		as.logger.WithError(err).Error("Failed to publish scaling decision event")
	}
	// Only an actual scale_up/scale_down triggers scaling; no_action (within
	// thresholds, cooldown, bounds) is audit-only via decision_made above.
	if decision.Action != ScalingActionNoAction {
		if err := as.publishScalingEvent(EventType(events.EventTypeScalingTriggered), targetID, decision, prediction); err != nil {
			as.logger.WithError(err).Error("Failed to publish scaling triggered event")
		}
	}

	return decision, nil
}

// GetPrediction forecasts resource use for a target. The forecast is of the
// metrics source (the host the autoscaler runs on), whatever the target is.
func (as *DefaultAutoScaler) GetPrediction(targetID string, horizonMinutes int) (*ResourcePrediction, error) {
	if _, exists := as.target(targetID); !exists {
		return nil, fmt.Errorf("%w: %s", ErrTargetNotFound, targetID)
	}

	// Get current metrics
	currentMetrics, err := as.metricsCollector.CollectMetrics()
	if err != nil {
		return nil, fmt.Errorf("failed to collect current metrics: %w", err)
	}

	return as.predict(currentMetrics, targetID, horizonMinutes)
}

func (as *DefaultAutoScaler) target(targetID string) (*AutoScalerTarget, bool) {
	as.mu.RLock()
	defer as.mu.RUnlock()
	target, exists := as.targets[targetID]
	return target, exists
}

func (as *DefaultAutoScaler) predict(current *MetricsData, targetID string, horizonMinutes int) (*ResourcePrediction, error) {
	prediction, err := as.predictor.Predict(current, horizonMinutes)
	if err != nil {
		return nil, err
	}
	prediction.TargetID = targetID
	if prediction.Metadata == nil {
		prediction.Metadata = map[string]interface{}{}
	}
	prediction.Metadata["samples_from"] = current.TargetID

	// Update metrics
	as.mu.Lock()
	as.predictionsCount++
	as.mu.Unlock()

	// Publish prediction event
	if err := as.publishScalingEvent(EventTypePredictionGenerated, targetID, nil, prediction); err != nil {
		as.logger.WithError(err).Error("Failed to publish prediction event")
	}

	return prediction, nil
}

// UpdateMetrics stores an externally supplied sample in the collector's
// history and delivers it to subscribers (including this auto-scaler's
// threshold check), so a caller-fed sample counts the same as a collected one.
func (as *DefaultAutoScaler) UpdateMetrics(metrics *MetricsData) error {
	if metrics == nil {
		return fmt.Errorf("metrics cannot be nil")
	}
	recorder, ok := as.metricsCollector.(interface{ Record(*MetricsData) error })
	if !ok {
		return fmt.Errorf("auto-scaler metrics collector does not accept external samples")
	}
	if err := recorder.Record(metrics); err != nil {
		return err
	}
	as.logger.WithFields(logrus.Fields{
		"target_id":    metrics.TargetID,
		"cpu_usage":    metrics.CPUUsage,
		"memory_usage": metrics.MemoryUsage,
		"timestamp":    metrics.Timestamp,
	}).Debug("External metrics update stored")
	return nil
}

// HandleMetrics implements MetricsHandler interface
func (as *DefaultAutoScaler) HandleMetrics(metrics *MetricsData) error {
	// This is called when new metrics are collected
	as.logger.WithFields(logrus.Fields{
		"target_id":    metrics.TargetID,
		"cpu_usage":    metrics.CPUUsage,
		"memory_usage": metrics.MemoryUsage,
	}).Debug("Processing new metrics")

	defaults := as.decisionEngine.GetThresholds()

	// Snapshot under the read lock. AddTarget and RemoveTarget write as.targets
	// from request goroutines while the collector calls HandleMetrics.
	as.mu.RLock()
	breached := make([]string, 0, len(as.targets))
	for targetID, target := range as.targets {
		thresholds := target.Thresholds
		if thresholds == nil {
			thresholds = defaults
		}
		if target.Enabled && (metrics.CPUUsage > thresholds.CPUScaleUpThreshold*1.2 ||
			metrics.MemoryUsage > thresholds.MemoryScaleUpThreshold*1.2) {
			breached = append(breached, targetID)
		}
	}
	as.mu.RUnlock()

	for _, targetID := range breached {
		if err := as.publishScalingEvent(EventTypeThresholdsBreach, targetID, nil, nil); err != nil {
			as.logger.WithError(err).Error("Failed to publish threshold breach event")
		}
	}

	return nil
}

// AddTarget adds an auto-scaling target, or replaces the one with its ID. Its
// thresholds apply to it alone; without them the defaults do.
func (as *DefaultAutoScaler) AddTarget(target *AutoScalerTarget) error {
	if target == nil {
		return fmt.Errorf("target cannot be nil")
	}

	if target.ID == "" {
		return fmt.Errorf("target ID cannot be empty")
	}

	if target.Thresholds != nil {
		if err := validateThresholds(target.Thresholds); err != nil {
			return err
		}
	}

	as.mu.Lock()
	defer as.mu.Unlock()

	target.UpdatedAt = time.Now()
	target.CreatedAt = target.UpdatedAt
	if replaced, exists := as.targets[target.ID]; exists {
		target.CreatedAt = replaced.CreatedAt
	}

	as.targets[target.ID] = target

	as.logger.WithFields(logrus.Fields{
		"target_id":   target.ID,
		"target_type": target.Type,
		"enabled":     target.Enabled,
	}).Info("Auto-scaling target added")

	return nil
}

// RemoveTarget removes an auto-scaling target
func (as *DefaultAutoScaler) RemoveTarget(targetID string) error {
	as.mu.Lock()
	defer as.mu.Unlock()

	if _, exists := as.targets[targetID]; !exists {
		return fmt.Errorf("target %s not found", targetID)
	}

	delete(as.targets, targetID)
	as.decisionEngine.ForgetTarget(targetID)

	as.logger.WithField("target_id", targetID).Info("Auto-scaling target removed")

	return nil
}

// GetTargets returns all auto-scaling targets
func (as *DefaultAutoScaler) GetTargets() map[string]*AutoScalerTarget {
	as.mu.RLock()
	defer as.mu.RUnlock()

	// Return a copy to avoid race conditions
	targets := make(map[string]*AutoScalerTarget)
	for id, target := range as.targets {
		targetCopy := *target
		targets[id] = &targetCopy
	}

	return targets
}

// GetStatus returns the current status of the auto-scaler
func (as *DefaultAutoScaler) GetStatus() *AutoScalerStatus {
	as.mu.RLock()
	defer as.mu.RUnlock()

	var uptime time.Duration
	if as.running {
		uptime = time.Since(as.startedAt)
	}

	return &AutoScalerStatus{
		Running:            as.running,
		RecommendationOnly: true,
		TargetsCount:       len(as.targets),
		DecisionsCount:     as.decisionsCount,
		PredictionsCount:   as.predictionsCount,
		LastDecisionTime:   as.lastDecisionTime,
		ModelInfo:          as.predictor.GetModelInfo(),
		Uptime:             uptime,
	}
}

// AutoScalerStatus represents the status of the auto-scaler
type AutoScalerStatus struct {
	Running bool `json:"running"`
	// RecommendationOnly is always true: there is no scaling actuator.
	RecommendationOnly bool          `json:"recommendation_only"`
	TargetsCount       int           `json:"targets_count"`
	DecisionsCount     uint64        `json:"decisions_count"`
	PredictionsCount   uint64        `json:"predictions_count"`
	LastDecisionTime   time.Time     `json:"last_decision_time"`
	ModelInfo          ModelInfo     `json:"model_info"`
	Uptime             time.Duration `json:"uptime"`
}

// Private methods

func (as *DefaultAutoScaler) monitoringLoop() {
	ticker := time.NewTicker(as.monitoringInterval)
	defer ticker.Stop()

	for {
		select {
		case <-as.ctx.Done():
			return
		case <-ticker.C:
			as.performMonitoringCycle()
		}
	}
}

func (as *DefaultAutoScaler) performMonitoringCycle() {
	as.logger.Debug("Performing auto-scaling monitoring cycle")

	as.trainModel()

	// Check each enabled target
	as.mu.RLock()
	targets := make([]*AutoScalerTarget, 0, len(as.targets))
	for _, target := range as.targets {
		if target.Enabled {
			targetCopy := *target
			targets = append(targets, &targetCopy)
		}
	}
	as.mu.RUnlock()

	for _, target := range targets {
		if _, err := as.GetScalingDecision(target.ID); err != nil {
			as.logger.WithError(err).WithField("target_id", target.ID).
				Error("Failed to get scaling decision during monitoring cycle")
		}
	}
}

// trainModel refits the predictor to the samples of the last day. It does
// nothing until there are enough of them.
func (as *DefaultAutoScaler) trainModel() {
	end := time.Now()
	history, err := as.metricsCollector.GetHistoricalMetrics(end.Add(-24*time.Hour), end)
	if err != nil {
		as.logger.WithError(err).Warn("Failed to get historical data for training")
		return
	}

	if err := as.predictor.Train(history); err != nil {
		if errors.Is(err, ErrInsufficientData) {
			as.logger.WithError(err).Debug("Prediction model not trained")
		} else {
			as.logger.WithError(err).Error("Failed to train prediction model")
		}
		return
	}

	as.logger.WithFields(logrus.Fields{
		"data_points": len(history),
		"accuracy":    as.predictor.GetAccuracy(),
	}).Debug("Prediction model trained")

	// Publish model retrained event
	if err := as.publishScalingEvent(EventTypeModelRetrained, "global", nil, nil); err != nil {
		as.logger.WithError(err).Error("Failed to publish model retrained event")
	}
}

func (as *DefaultAutoScaler) publishScalingEvent(eventType EventType, targetID string, decision *ScalingDecision, prediction *ResourcePrediction) error {
	if as.eventBus == nil {
		return nil // Event bus not configured
	}

	event := &events.OrchestrationEvent{
		Type:      events.EventType(eventType),
		Source:    "autoscaler",
		Target:    targetID,
		Timestamp: time.Now(),
		Data: map[string]interface{}{
			"event_type": eventType,
			"target_id":  targetID,
		},
		Priority: events.PriorityNormal,
	}

	if decision != nil {
		event.Data["decision"] = decision
	}

	if prediction != nil {
		event.Data["prediction"] = prediction
	}

	return as.eventBus.Publish(as.ctx, event)
}
