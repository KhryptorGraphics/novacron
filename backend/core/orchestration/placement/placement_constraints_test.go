package placement

import (
	"context"
	"testing"

	"github.com/sirupsen/logrus"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// TestPlacementLatencyConstraint: network_latency compares the node's measured
// round-trip time to max_latency_ms; an unmeasured node fails a hard budget.
func TestPlacementLatencyConstraint(t *testing.T) {
	logger := logrus.New()
	nodes := testNodes()
	near, far := 2.0, 40.0
	nodes[0].LatencyMs = &near
	nodes[1].LatencyMs = &far

	engine := NewDefaultPlacementEngine(logger)
	engine.SetNodeSource(func(context.Context) ([]*Node, error) { return nodes, nil })

	req := &PlacementRequest{
		VMID: "vm-lat",
		VMSpec: VMSpec{CPU: 1, Memory: 1024, Storage: 10},
		Constraints: []Constraint{{
			Type:        ConstraintTypeNetworkLatency,
			Enforcement: EnforcementHard,
			Parameters:  map[string]interface{}{"max_latency_ms": 10.0},
		}},
	}
	decision, err := engine.PlaceVM(context.Background(), req)
	require.NoError(t, err)
	assert.Equal(t, "node-1", decision.SelectedNode)

	// Unmeasured node fails the hard budget: clear the fast node's latency and
	// set a budget below the slow node's so no node is feasible.
	nodes[0].LatencyMs = nil
	req.Constraints[0].Parameters["max_latency_ms"] = 5.0
	_, err = engine.PlaceVM(context.Background(), req)
	assert.ErrorContains(t, err, "no feasible nodes found")
}

// TestPlacementCostConstraint: cost compares node.Cost to max_cost_per_hour.
func TestPlacementCostConstraint(t *testing.T) {
	logger := logrus.New()
	engine := newTestEngine(logger)

	req := &PlacementRequest{
		VMID: "vm-cost",
		VMSpec: VMSpec{CPU: 1, Memory: 1024, Storage: 10},
		Constraints: []Constraint{{
			Type:        ConstraintTypeCost,
			Enforcement: EnforcementHard,
			Parameters:  map[string]interface{}{"max_cost_per_hour": 0.15},
		}},
		Strategy: StrategyBalanced,
	}
	decision, err := engine.PlaceVM(context.Background(), req)
	require.NoError(t, err)
	// node-1 costs 0.10, node-2 costs 0.20
	assert.Equal(t, "node-1", decision.SelectedNode)
}

// TestPlacementRejectsUnknownOrMalformedConstraints: unknown types, compliance
// (not enforced), and missing parameters are 400-level validation errors, not
// silent no-ops.
func TestPlacementRejectsUnknownOrMalformedConstraints(t *testing.T) {
	engine := newTestEngine(logrus.New())
	for name, constraint := range map[string]Constraint{
		"unknown type":  {Type: ConstraintType("bogus"), Enforcement: EnforcementHard, Parameters: map[string]interface{}{}},
		"compliance":    {Type: ConstraintTypeCompliance, Enforcement: EnforcementHard, Parameters: map[string]interface{}{}},
		"latency no":    {Type: ConstraintTypeNetworkLatency, Enforcement: EnforcementHard, Parameters: map[string]interface{}{}},
		"cost no":       {Type: ConstraintTypeCost, Enforcement: EnforcementHard, Parameters: map[string]interface{}{}},
		"availability0": {Type: ConstraintTypeAvailability, Enforcement: EnforcementHard, Parameters: nil},
	} {
		t.Run(name, func(t *testing.T) {
			req := &PlacementRequest{
				VMID:        "vm-bad",
				VMSpec:      VMSpec{CPU: 1, Memory: 1024, Storage: 10},
				Constraints: []Constraint{constraint},
			}
			_, err := engine.PlaceVM(context.Background(), req)
			assert.ErrorIs(t, err, ErrInvalidConstraint)
		})
	}
}

// TestPlacementSoftLatencyScore: a soft latency budget prefers nodes inside
// the budget and falls off toward zero at twice the budget.
func TestPlacementSoftLatencyScore(t *testing.T) {
	logger := logrus.New()
	engine := NewDefaultPlacementEngine(logger)
	nodes := testNodes()
	inBudget, double := 4.0, 20.0
	nodes[0].LatencyMs = &inBudget
	nodes[1].LatencyMs = &double
	engine.SetNodeSource(func(context.Context) ([]*Node, error) { return nodes, nil })

	req := &PlacementRequest{
		VMID: "vm-soft-lat",
		VMSpec: VMSpec{CPU: 1, Memory: 1024, Storage: 10},
		Constraints: []Constraint{{
			Type:        ConstraintTypeNetworkLatency,
			Enforcement: EnforcementSoft,
			Parameters:  map[string]interface{}{"max_latency_ms": 10.0},
		}},
		Strategy: StrategyBalanced,
	}
	decision, err := engine.PlaceVM(context.Background(), req)
	require.NoError(t, err)
	assert.Equal(t, "node-1", decision.SelectedNode)
}
