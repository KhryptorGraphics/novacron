package autoscaling

import (
	"fmt"
	"math"
	"sync"
	"time"

	"github.com/sirupsen/logrus"
)

// DefaultScalingDecisionEngine implements the ScalingDecisionEngine interface
type DefaultScalingDecisionEngine struct {
	mu          sync.RWMutex
	logger      *logrus.Logger
	thresholds  *ScalingThresholds
	cooldowns   map[string]time.Time // targetID -> last scaling time
	scaleStates map[string]*ScaleState // targetID -> current scale state
}

// ScaleState represents the current scaling state for a target
type ScaleState struct {
	CurrentReplicas int
	DesiredReplicas int
	LastScaleTime   time.Time
	ScaleHistory    []ScalingEvent
}

// ScalingEvent represents a historical scaling event
type ScalingEvent struct {
	Timestamp time.Time
	Action    ScalingAction
	From      int
	To        int
	Reason    string
}

// NewDefaultScalingDecisionEngine creates a new scaling decision engine
func NewDefaultScalingDecisionEngine(logger *logrus.Logger) *DefaultScalingDecisionEngine {
	return &DefaultScalingDecisionEngine{
		logger:   logger,
		cooldowns: make(map[string]time.Time),
		scaleStates: make(map[string]*ScaleState),
		thresholds: &ScalingThresholds{
			CPUScaleUpThreshold:      0.7,
			CPUScaleDownThreshold:    0.3,
			MemoryScaleUpThreshold:   0.8,
			MemoryScaleDownThreshold: 0.4,
			MinReplicas:              1,
			MaxReplicas:              10,
			CooldownPeriod:           5 * time.Minute,
			ScaleUpStabilization:     30 * time.Second,
			ScaleDownStabilization:   5 * time.Minute,
			PredictionWeight:         0.3, // 30% weight to prediction, 70% to current
		},
	}
}

// forecastlessConfidence is the confidence of a scale recommendation that rests
// on the current values alone, without a forecast.
const forecastlessConfidence = 0.5

// MakeDecision recommends an action for current.TargetID from the current
// metrics and, when there is one, the prediction.
func (e *DefaultScalingDecisionEngine) MakeDecision(prediction *ResourcePrediction, current *MetricsData, thresholds *ScalingThresholds) (*ScalingDecision, error) {
	if current == nil {
		return nil, fmt.Errorf("current metrics cannot be nil")
	}

	e.mu.Lock()
	defer e.mu.Unlock()

	if thresholds == nil {
		thresholds = e.thresholds
	}
	targetID := current.TargetID
	now := time.Now()

	// Initialize scale state if not exists
	if _, exists := e.scaleStates[targetID]; !exists {
		e.scaleStates[targetID] = &ScaleState{
			CurrentReplicas: current.ActiveVMs,
			DesiredReplicas: current.ActiveVMs,
			LastScaleTime:   now,
			ScaleHistory:    make([]ScalingEvent, 0),
		}
	}

	scaleState := e.scaleStates[targetID]
	// The latest measurement; 0 when the source does not count replicas.
	scaleState.CurrentReplicas = current.ActiveVMs

	// Check cooldown period
	if lastCooldown, exists := e.cooldowns[targetID]; exists {
		if now.Before(lastCooldown.Add(thresholds.CooldownPeriod)) {
			return &ScalingDecision{
				RecommendationOnly: true,
				TargetID:           targetID,
				DecisionTime:       now,
				Action:             ScalingActionNoAction,
				CurrentScale:       scaleState.CurrentReplicas,
				TargetScale:        scaleState.CurrentReplicas,
				Reason:             fmt.Sprintf("In cooldown period until %v", lastCooldown.Add(thresholds.CooldownPeriod)),
				Confidence:         1.0,
				CooldownUntil:      lastCooldown.Add(thresholds.CooldownPeriod),
			}, nil
		}
	}

	combinedCPU, combinedMemory := current.CPUUsage, current.MemoryUsage
	metadata := map[string]interface{}{
		"current_cpu":    current.CPUUsage,
		"current_memory": current.MemoryUsage,
	}
	if prediction == nil {
		metadata["forecast"] = "unavailable"
	} else {
		// Weigh the forecast against the current values.
		weight := thresholds.PredictionWeight
		combinedCPU = current.CPUUsage*(1-weight) + prediction.PredictedCPU*weight
		combinedMemory = current.MemoryUsage*(1-weight) + prediction.PredictedMemory*weight
		metadata["predicted_cpu"] = prediction.PredictedCPU
		metadata["predicted_memory"] = prediction.PredictedMemory
		metadata["trend_direction"] = prediction.TrendDirection
	}
	metadata["combined_cpu"] = combinedCPU
	metadata["combined_memory"] = combinedMemory

	// Make scaling decision
	action, targetScale, reason, confidence := e.evaluateScalingNeed(
		combinedCPU,
		combinedMemory,
		scaleState,
		prediction,
		thresholds,
	)

	decision := &ScalingDecision{
		RecommendationOnly: true,
		TargetID:           targetID,
		DecisionTime:       now,
		Action:             action,
		CurrentScale:       scaleState.CurrentReplicas,
		TargetScale:        targetScale,
		Reason:             reason,
		Confidence:         confidence,
		Metadata:           metadata,
	}

	// Update state if scaling action is needed
	if action != ScalingActionNoAction {
		e.updateScaleState(targetID, action, targetScale, reason, now)
		e.cooldowns[targetID] = now
	}

	e.logger.WithFields(logrus.Fields{
		"target_id":       targetID,
		"action":          action,
		"current_scale":   decision.CurrentScale,
		"target_scale":    decision.TargetScale,
		"combined_cpu":    combinedCPU,
		"combined_memory": combinedMemory,
		"confidence":      confidence,
		"reason":          reason,
	}).Info("Scaling decision made")

	return decision, nil
}

// ForgetTarget drops the cooldown and replica state of a removed target.
func (e *DefaultScalingDecisionEngine) ForgetTarget(targetID string) {
	e.mu.Lock()
	defer e.mu.Unlock()

	delete(e.scaleStates, targetID)
	delete(e.cooldowns, targetID)
}

// SetThresholds sets the default scaling thresholds
func (e *DefaultScalingDecisionEngine) SetThresholds(thresholds *ScalingThresholds) error {
	if thresholds == nil {
		return fmt.Errorf("thresholds cannot be nil")
	}

	if err := validateThresholds(thresholds); err != nil {
		return err
	}

	e.mu.Lock()
	defer e.mu.Unlock()

	e.thresholds = thresholds

	e.logger.WithFields(logrus.Fields{
		"cpu_scale_up":     thresholds.CPUScaleUpThreshold,
		"cpu_scale_down":   thresholds.CPUScaleDownThreshold,
		"memory_scale_up":  thresholds.MemoryScaleUpThreshold,
		"memory_scale_down": thresholds.MemoryScaleDownThreshold,
		"min_replicas":     thresholds.MinReplicas,
		"max_replicas":     thresholds.MaxReplicas,
	}).Info("Scaling thresholds updated")

	return nil
}

// GetThresholds returns current scaling thresholds
func (e *DefaultScalingDecisionEngine) GetThresholds() *ScalingThresholds {
	e.mu.RLock()
	defer e.mu.RUnlock()

	// Return a copy to avoid race conditions
	thresholds := *e.thresholds
	return &thresholds
}

// GetScaleState returns the current scale state for a target
func (e *DefaultScalingDecisionEngine) GetScaleState(targetID string) (*ScaleState, bool) {
	e.mu.RLock()
	defer e.mu.RUnlock()

	state, exists := e.scaleStates[targetID]
	if !exists {
		return nil, false
	}

	// Return a copy
	stateCopy := *state
	stateCopy.ScaleHistory = make([]ScalingEvent, len(state.ScaleHistory))
	copy(stateCopy.ScaleHistory, state.ScaleHistory)

	return &stateCopy, true
}

// GetScalingHistory returns the scaling history for a target
func (e *DefaultScalingDecisionEngine) GetScalingHistory(targetID string, limit int) ([]ScalingEvent, error) {
	e.mu.RLock()
	defer e.mu.RUnlock()

	state, exists := e.scaleStates[targetID]
	if !exists {
		return nil, fmt.Errorf("no scaling state found for target %s", targetID)
	}

	history := state.ScaleHistory
	if limit > 0 && len(history) > limit {
		// Return the most recent events
		start := len(history) - limit
		history = history[start:]
	}

	// Return a copy
	result := make([]ScalingEvent, len(history))
	copy(result, history)

	return result, nil
}

// Private methods

func (e *DefaultScalingDecisionEngine) evaluateScalingNeed(
	cpu, memory float64,
	state *ScaleState,
	prediction *ResourcePrediction,
	thresholds *ScalingThresholds,
) (ScalingAction, int, string, float64) {

	currentReplicas := state.CurrentReplicas
	targetReplicas := currentReplicas

	// Check if we need to scale up
	scaleUpNeeded := false
	scaleUpReason := ""

	if cpu > thresholds.CPUScaleUpThreshold {
		scaleUpNeeded = true
		scaleUpReason = fmt.Sprintf("CPU usage %.2f%% exceeds threshold %.2f%%", 
			cpu*100, thresholds.CPUScaleUpThreshold*100)
	} else if memory > thresholds.MemoryScaleUpThreshold {
		scaleUpNeeded = true
		scaleUpReason = fmt.Sprintf("Memory usage %.2f%% exceeds threshold %.2f%%",
			memory*100, thresholds.MemoryScaleUpThreshold*100)
	}

	// Consider trend direction for proactive scaling
	if prediction != nil && prediction.TrendDirection == TrendIncreasing && prediction.Confidence > 0.7 {
		if cpu > thresholds.CPUScaleUpThreshold*0.8 {
			scaleUpNeeded = true
			scaleUpReason = fmt.Sprintf("Proactive scaling due to increasing trend (confidence: %.2f)", 
				prediction.Confidence)
		}
	}

	// Check if we need to scale down
	scaleDownNeeded := false
	scaleDownReason := ""

	if cpu < thresholds.CPUScaleDownThreshold && memory < thresholds.MemoryScaleDownThreshold {
		scaleDownNeeded = true
		scaleDownReason = fmt.Sprintf("CPU usage %.2f%% and memory usage %.2f%% below thresholds",
			cpu*100, memory*100)
	}

	// Determine action and target scale
	var action ScalingAction
	var reason string
	confidence := 0.8 // Base confidence

	// Without a replica count there is no target to compute and no replica
	// bound to apply: only the direction is recommended.
	counted := currentReplicas > 0

	if scaleUpNeeded && !scaleDownNeeded {
		if counted {
			targetReplicas = e.calculateScaleUpTarget(currentReplicas, cpu, memory)
		}
		if !counted || (targetReplicas > currentReplicas && targetReplicas <= thresholds.MaxReplicas) {
			action = ScalingActionScaleUp
			reason = scaleUpReason
			confidence = e.calculateConfidence(prediction, true)
		} else {
			action = ScalingActionNoAction
			reason = "Scale up desired but would exceed max replicas or no change needed"
		}
	} else if scaleDownNeeded && !scaleUpNeeded {
		if counted {
			targetReplicas = e.calculateScaleDownTarget(currentReplicas, cpu, memory, thresholds.MinReplicas)
		}
		if !counted || (targetReplicas < currentReplicas && targetReplicas >= thresholds.MinReplicas) {
			action = ScalingActionScaleDown
			reason = scaleDownReason
			confidence = e.calculateConfidence(prediction, false)
		} else {
			action = ScalingActionNoAction
			reason = "Scale down desired but would go below min replicas or no change needed"
		}
	} else {
		action = ScalingActionNoAction
		reason = "Metrics within acceptable thresholds"
		confidence = 1.0
	}

	// Handle conflicting signals (both scale up and down needed)
	if scaleUpNeeded && scaleDownNeeded {
		action = ScalingActionNoAction
		reason = "Conflicting scaling signals - no action taken"
		confidence = 0.5
	}

	return action, targetReplicas, reason, confidence
}

func (e *DefaultScalingDecisionEngine) calculateScaleUpTarget(current int, cpu, memory float64) int {
	// Calculate how much more capacity we need
	utilizationFactor := math.Max(cpu, memory)
	
	// Simple calculation: if we're at 80% utilization, we need 25% more capacity
	// targetCapacity = currentCapacity / (targetUtilization / currentUtilization)
	targetUtilization := 0.6 // Target 60% utilization after scaling
	scaleFactor := utilizationFactor / targetUtilization
	
	targetReplicas := int(math.Ceil(float64(current) * scaleFactor))
	
	// Don't scale up too aggressively - limit to doubling
	if targetReplicas > current*2 {
		targetReplicas = current * 2
	}
	
	// Ensure minimum increase
	if targetReplicas == current {
		targetReplicas = current + 1
	}
	
	return targetReplicas
}

func (e *DefaultScalingDecisionEngine) calculateScaleDownTarget(current int, cpu, memory float64, minReplicas int) int {
	// Calculate how much capacity we can remove
	utilizationFactor := math.Max(cpu, memory)
	
	// Conservative scale down - ensure we maintain at least 70% target utilization
	targetUtilization := 0.7
	scaleFactor := utilizationFactor / targetUtilization
	
	targetReplicas := int(math.Floor(float64(current) * scaleFactor))
	
	// Don't scale down too aggressively - limit to halving
	if targetReplicas < current/2 {
		targetReplicas = current / 2
	}
	
	// Ensure minimum decrease
	if targetReplicas == current {
		targetReplicas = current - 1
	}
	
	// Ensure we don't go below minimum
	if targetReplicas < minReplicas {
		targetReplicas = minReplicas
	}
	
	return targetReplicas
}

func (e *DefaultScalingDecisionEngine) calculateConfidence(prediction *ResourcePrediction, isScaleUp bool) float64 {
	if prediction == nil {
		return forecastlessConfidence
	}
	baseConfidence := prediction.Confidence
	
	// Adjust confidence based on trend direction consistency
	if isScaleUp && prediction.TrendDirection == TrendIncreasing {
		baseConfidence += 0.1
	} else if !isScaleUp && prediction.TrendDirection == TrendDecreasing {
		baseConfidence += 0.1
	}
	
	// Ensure confidence is within valid range
	if baseConfidence < 0.1 {
		baseConfidence = 0.1
	} else if baseConfidence > 1.0 {
		baseConfidence = 1.0
	}
	
	return baseConfidence
}

func (e *DefaultScalingDecisionEngine) updateScaleState(targetID string, action ScalingAction, targetScale int, reason string, timestamp time.Time) {
	state := e.scaleStates[targetID]
	
	// Create scaling event
	event := ScalingEvent{
		Timestamp: timestamp,
		Action:    action,
		From:      state.CurrentReplicas,
		To:        targetScale,
		Reason:    reason,
	}
	
	// Update state
	state.DesiredReplicas = targetScale
	state.LastScaleTime = timestamp
	state.ScaleHistory = append(state.ScaleHistory, event)
	
	// Keep only last 100 events
	if len(state.ScaleHistory) > 100 {
		state.ScaleHistory = state.ScaleHistory[1:]
	}
}

// validateThresholds rejects thresholds that cannot work. Usage thresholds are
// fractions of capacity, like the samples they are compared with. The error
// wraps ErrInvalidThresholds.
func validateThresholds(thresholds *ScalingThresholds) error {
	for _, usage := range []struct {
		name  string
		value float64
	}{
		{"cpu_scale_up_threshold", thresholds.CPUScaleUpThreshold},
		{"cpu_scale_down_threshold", thresholds.CPUScaleDownThreshold},
		{"memory_scale_up_threshold", thresholds.MemoryScaleUpThreshold},
		{"memory_scale_down_threshold", thresholds.MemoryScaleDownThreshold},
	} {
		if usage.value < 0 || usage.value > 1 {
			return fmt.Errorf("%w: %s must be a fraction between 0 and 1, got %g", ErrInvalidThresholds, usage.name, usage.value)
		}
	}

	if thresholds.CPUScaleUpThreshold <= thresholds.CPUScaleDownThreshold {
		return fmt.Errorf("%w: CPU scale up threshold must be greater than scale down threshold", ErrInvalidThresholds)
	}
	
	if thresholds.MemoryScaleUpThreshold <= thresholds.MemoryScaleDownThreshold {
		return fmt.Errorf("%w: memory scale up threshold must be greater than scale down threshold", ErrInvalidThresholds)
	}
	
	if thresholds.MinReplicas < 1 {
		return fmt.Errorf("%w: minimum replicas must be at least 1", ErrInvalidThresholds)
	}
	
	if thresholds.MaxReplicas < thresholds.MinReplicas {
		return fmt.Errorf("%w: maximum replicas must be greater than or equal to minimum replicas", ErrInvalidThresholds)
	}
	
	if thresholds.PredictionWeight < 0 || thresholds.PredictionWeight > 1 {
		return fmt.Errorf("%w: prediction weight must be between 0 and 1", ErrInvalidThresholds)
	}
	
	return nil
}