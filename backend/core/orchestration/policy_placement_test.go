package orchestration

import (
	"testing"

	"github.com/khryptorgraphics/novacron/backend/core/orchestration/placement"
	"github.com/sirupsen/logrus"
)

func TestPolicyPlacementMappingIsHonest(t *testing.T) {
	// A placement policy with no preferences asks for no preference at all.
	noPrefs := PolicyRule{Type: RuleTypePlacement, Enabled: true, Parameters: map[string]interface{}{"max_cpu_utilization": 0.7}}
	if got := placementPreferencesForRule(noPrefs); len(got) != 0 {
		t.Fatalf("rule without preferences mapped to %v", got)
	}
	// A rule that names preferences gets exactly those, with their weights.
	withPrefs := PolicyRule{Type: RuleTypePlacement, Enabled: true, Parameters: map[string]interface{}{
		"preferences": []interface{}{map[string]interface{}{"type": "low_cost", "weight": 2.0}},
	}}
	got := placementPreferencesForRule(withPrefs)
	if len(got) != 1 || got[0].Type != placement.PreferenceTypeLowCost || got[0].Weight != 2.0 {
		t.Fatalf("preferences = %v", got)
	}
}

func TestPolicyConstraintMapping(t *testing.T) {
	rule := PolicyRule{Type: RuleTypePlacement, Enabled: true, Priority: 4, Parameters: map[string]interface{}{
		"max_cpu_utilization": 0.8,
		"min_health":          0.9,
		"max_latency_ms":      15.0,
		"max_cost_per_hour":   0.5,
		"constraints": []interface{}{
			map[string]interface{}{"type": "anti_affinity", "enforcement": "hard",
				"parameters": map[string]interface{}{"labels": map[string]interface{}{"zone": "a"}}},
		},
	}}
	constraints := placementConstraintsForRule(rule)
	byType := map[placement.ConstraintType]placement.Constraint{}
	for _, c := range constraints {
		byType[c.Type] = c
	}
	for _, want := range []placement.ConstraintType{
		placement.ConstraintTypeResourceLimit, placement.ConstraintTypeAvailability,
		placement.ConstraintTypeNetworkLatency, placement.ConstraintTypeCost,
		placement.ConstraintTypeAntiAffinity,
	} {
		if _, ok := byType[want]; !ok {
			t.Errorf("missing %s constraint in %v", want, constraints)
		}
	}
	// The resource-limit constraint carries only the resource keys, not the
	// whole parameter map with preferences and constraints.
	res := byType[placement.ConstraintTypeResourceLimit]
	if len(res.Parameters) != 1 || res.Parameters["max_cpu_utilization"] != 0.8 {
		t.Errorf("resource-limit parameters = %v", res.Parameters)
	}
	if byType[placement.ConstraintTypeAntiAffinity].Enforcement != placement.EnforcementHard {
		t.Errorf("anti-affinity enforcement = %q, want hard", byType[placement.ConstraintTypeAntiAffinity].Enforcement)
	}
}

// A policy with no placement rules contributes nothing to a placement request.
func TestGetRelevantConstraintsAndPreferencesEmpty(t *testing.T) {
	engine := NewDefaultOrchestrationEngine(logrus.New())
	if c := engine.getRelevantConstraints(map[string]string{"app": "web"}); len(c) != 0 {
		t.Fatalf("constraints = %v, want none", c)
	}
	if p := engine.getRelevantPreferences(map[string]string{"app": "web"}); len(p) != 0 {
		t.Fatalf("preferences = %v, want none", p)
	}
}
