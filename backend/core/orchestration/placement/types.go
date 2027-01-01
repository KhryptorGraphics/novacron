package placement

// Constraint represents a constraint for orchestration decisions
type Constraint struct {
	Type        ConstraintType         `json:"type"`
	Enforcement ConstraintEnforcement  `json:"enforcement"`
	Parameters  map[string]interface{} `json:"parameters"`
	Weight      float64                `json:"weight,omitempty"`
}

// ConstraintType defines the type of constraint
type ConstraintType string

const (
	ConstraintTypeAffinity       ConstraintType = "affinity"
	ConstraintTypeAntiAffinity   ConstraintType = "anti_affinity"
	ConstraintTypeResourceLimit  ConstraintType = "resource_limit"
	ConstraintTypeNetworkLatency ConstraintType = "network_latency"
	ConstraintTypeCompliance     ConstraintType = "compliance"
	ConstraintTypeCost           ConstraintType = "cost"
	ConstraintTypeAvailability   ConstraintType = "availability"
)

// ConstraintEnforcement defines how strictly a constraint should be enforced
type ConstraintEnforcement string

const (
	EnforcementHard       ConstraintEnforcement = "hard"       // Must be satisfied
	EnforcementSoft       ConstraintEnforcement = "soft"       // Preferred but can be violated
	EnforcementPreferred  ConstraintEnforcement = "preferred"  // Weighted preference
)

// checkLatencyConstraint reports whether node's measured round-trip time is
// within the constraint's max_latency_ms budget. A node with no measurement
// (LatencyMs nil) cannot prove the budget and fails it.
func checkLatencyConstraint(constraint Constraint, node *Node) bool {
	budget, ok := latencyBudgetMs(constraint)
	if !ok || budget <= 0 || node.LatencyMs == nil {
		return false
	}
	return *node.LatencyMs <= budget
}

// softLatencyScore scores how far inside the budget a node's measured RTT is
// (1 inside, falling linearly to 0 at twice the budget, 0 unmeasured).
func softLatencyScore(constraint Constraint, node *Node) float64 {
	budget, ok := latencyBudgetMs(constraint)
	if !ok || budget <= 0 || node.LatencyMs == nil {
		return 0
	}
	rtt := *node.LatencyMs
	if rtt <= budget {
		return 1
	}
	if rtt >= 2*budget {
		return 0
	}
	return 1 - (rtt-budget)/budget
}

// checkCostConstraint reports whether node.Cost is within max_cost_per_hour.
func checkCostConstraint(constraint Constraint, node *Node) bool {
	maxCost, ok := constraint.Parameters["max_cost_per_hour"].(float64)
	if !ok {
		return false
	}
	return node.Cost <= maxCost
}