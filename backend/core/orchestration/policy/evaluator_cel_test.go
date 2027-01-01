package policy

import (
	"io"
	"testing"
	"time"

	"github.com/sirupsen/logrus"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func newTestPolicyEngine() *DefaultPolicyEngine {
	logger := logrus.New()
	logger.SetOutput(io.Discard)
	return NewDefaultPolicyEngine(logger, nil)
}

func TestCELCompoundExpressions(t *testing.T) {
	evaluator := newTestEvaluator()
	context := &PolicyEvaluationContext{
		ResourceType: ResourceTypeVM,
		Namespace:    "prod",
		Timestamp:    time.Date(2026, 1, 5, 9, 0, 0, 0, time.UTC),
		Labels:       map[string]string{"env": "prod", "tier": "web"},
		Metrics:      map[string]float64{"cpu": 0.85, "memory": 0.4, "replicas": 3},
		Attributes:   map[string]interface{}{"replicas": float64(3), "pinned": false},
	}

	for expression, want := range map[string]bool{
		`metrics.cpu >= 0.8 && labels.env == "prod"`:                        true,
		`metrics.cpu >= 0.8 && metrics.memory >= 0.8`:                       false,
		`metrics.cpu <= 0.5 || labels.tier != "db"`:                         true,
		`metrics.cpu <= 0.85 && metrics.memory != 0.4`:                      false,
		`(metrics.cpu > 0.9 || metrics.memory < 0.5) && !attributes.pinned`: true,
		`metrics.replicas >= 3 && attributes.replicas <= 2`:                 false,
		`resource_type == "vm" && resource_namespace in ["prod", "stage"]`:  true,
		`has(labels.owner) || timestamp.getHours() < 8`:                     false,
	} {
		matched, err := evaluator.EvaluateCondition(&RuleCondition{CELExpression: expression}, context)
		require.NoError(t, err, expression)
		assert.Equal(t, want, matched, expression)
	}
}

func TestInvalidCELExpressionIsRejected(t *testing.T) {
	engine := newTestPolicyEngine()
	withCondition := func(expression string) *OrchestrationPolicy {
		return &OrchestrationPolicy{Name: "p", Enabled: true, Rules: []*PolicyRule{{
			Name: "r", Enabled: true, Conditions: []*RuleCondition{{CELExpression: expression}},
		}}}
	}

	for name, invalid := range map[string]string{
		"syntax":           `metrics.cpu >`,
		"unknown variable": `cpu > 0.5`,
		"wrong types":      `labels.env > 1`,
		"not boolean":      `1 + 1`,
		"placeholder":      `${metrics.cpu} > 0.5`,
	} {
		result, err := engine.ValidatePolicy(withCondition(invalid))
		require.NoError(t, err)
		assert.False(t, result.Valid, name)
		require.Len(t, result.Errors, 1, name)
		assert.Equal(t, "rules[0].conditions[0].cel_expression", result.Errors[0].Field, name)
		assert.ErrorIs(t, engine.CreatePolicy(withCondition(invalid)), ErrInvalidPolicy, name)
	}

	selector := withCondition("true")
	selector.Selector = &PolicySelector{CELExpression: `labels.env ==`}
	result, err := engine.ValidatePolicy(selector)
	require.NoError(t, err)
	require.Len(t, result.Errors, 1)
	assert.Equal(t, "selector.cel_expression", result.Errors[0].Field)

	policies, err := engine.ListPolicies(nil)
	require.NoError(t, err)
	assert.Empty(t, policies)
}

func TestExistenceOperatorsSeeAbsentFields(t *testing.T) {
	evaluator := newTestEvaluator()
	context := &PolicyEvaluationContext{User: "ana", Labels: map[string]string{"env": "prod", "empty": ""}}
	matches := func(field string, operator ConditionOperator) bool {
		matched, err := evaluator.EvaluateCondition(&RuleCondition{Field: field, Operator: operator}, context)
		require.NoError(t, err, field)
		return matched
	}

	for field, present := range map[string]bool{
		"labels.env": true, "labels.empty": true, "labels.owner": false, "tags.team": false,
		"metrics.cpu": false, "attributes.x": false, "event_data.x": false,
		"user": true, "namespace": false, "timestamp": false,
	} {
		assert.Equal(t, present, matches(field, OperatorExists), "exists %s", field)
		assert.Equal(t, !present, matches(field, OperatorNotExists), "not_exists %s", field)
	}
	// A comparison with an absent field stays unmatched, without being an error.
	assert.False(t, matches("labels.owner", OperatorNotEquals))

	// A field name that does not exist is an error, not an absent field.
	for _, field := range []string{"lables.env", "cpu"} {
		matched, err := evaluator.EvaluateCondition(&RuleCondition{Field: field, Operator: OperatorNotExists}, context)
		assert.Error(t, err, field)
		assert.False(t, matched, field)
	}
}

func TestEvaluationErrorsAreReported(t *testing.T) {
	engine := newTestPolicyEngine()
	require.NoError(t, engine.CreatePolicy(&OrchestrationPolicy{
		ID: "condition", Name: "gpu", Enabled: true, Priority: 2,
		Rules: []*PolicyRule{{Name: "busy", Enabled: true, Conditions: []*RuleCondition{
			{ID: "c1", CELExpression: `metrics.gpu > 0.5`},
		}}},
	}))
	require.NoError(t, engine.CreatePolicy(&OrchestrationPolicy{
		ID: "selector", Name: "team", Enabled: true, Priority: 1,
		Selector: &PolicySelector{CELExpression: `labels.team == "db"`},
		Rules:    []*PolicyRule{{Name: "always", Enabled: true}},
	}))

	results, err := engine.EvaluateAllPolicies(&PolicyEvaluationContext{Metrics: map[string]float64{"cpu": 0.1}})
	require.NoError(t, err)
	require.Len(t, results, 2)

	assert.Equal(t, "condition", results[0].PolicyID)
	assert.False(t, results[0].Matched)
	require.Len(t, results[0].Errors, 1)
	assert.Contains(t, results[0].Errors[0], "no such key: gpu")
	assert.Contains(t, results[0].Explanation, "no such key: gpu")
	assert.Equal(t, "no such key: gpu", results[0].RuleResults[0].ConditionResults[0].Error)

	assert.Equal(t, "selector", results[1].PolicyID)
	assert.False(t, results[1].Matched)
	require.Len(t, results[1].Errors, 1)
	assert.Contains(t, results[1].Errors[0], "selector: no such key: team")

	single, err := engine.EvaluatePolicy("condition", &PolicyEvaluationContext{Metrics: map[string]float64{"gpu": 0.9}})
	require.NoError(t, err)
	assert.True(t, single.Matched)
	assert.Empty(t, single.Errors)
}
