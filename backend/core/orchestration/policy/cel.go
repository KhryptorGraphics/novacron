package policy

import (
	"fmt"
	"sync"

	"github.com/google/cel-go/cel"
)

// celEnvironment declares what a CEL expression can read: the fields of
// PolicyEvaluationContext under their JSON names, except that namespace is a
// reserved word in CEL and therefore resource_namespace.
var celEnvironment = sync.OnceValues(func() (*cel.Env, error) {
	stringMap := cel.MapType(cel.StringType, cel.StringType)
	anyMap := cel.MapType(cel.StringType, cel.DynType)
	return cel.NewEnv(
		cel.Variable("resource_type", cel.StringType),
		cel.Variable("resource_id", cel.StringType),
		cel.Variable("resource_namespace", cel.StringType),
		cel.Variable("user", cel.StringType),
		cel.Variable("event_type", cel.StringType),
		cel.Variable("request_source", cel.StringType),
		cel.Variable("timestamp", cel.TimestampType),
		cel.Variable("labels", stringMap),
		cel.Variable("tags", stringMap),
		cel.Variable("metrics", cel.MapType(cel.StringType, cel.DoubleType)),
		cel.Variable("attributes", anyMap),
		cel.Variable("event_data", anyMap),
		// metrics.cpu > 80 compares a double with an int literal.
		cel.CrossTypeNumericComparisons(true),
	)
})

// compileExpression parses and type-checks a CEL expression that has to yield
// a boolean.
func compileExpression(expression string) (cel.Program, error) {
	env, err := celEnvironment()
	if err != nil {
		return nil, fmt.Errorf("CEL environment: %w", err)
	}
	ast, issues := env.Compile(expression)
	if err := issues.Err(); err != nil {
		return nil, err
	}
	// dyn (e.g. attributes.enabled) is only known at evaluation time.
	if out := ast.OutputType(); !out.IsExactType(cel.BoolType) && !out.IsExactType(cel.DynType) {
		return nil, fmt.Errorf("expression yields %s, not bool", out)
	}
	return env.Program(ast)
}

// celVariables binds the declared variables to the evaluation context.
func celVariables(context *PolicyEvaluationContext) map[string]any {
	return map[string]any{
		"resource_type":      string(context.ResourceType),
		"resource_id":        context.ResourceID,
		"resource_namespace": context.Namespace,
		"user":               context.User,
		"event_type":         context.EventType,
		"request_source":     context.RequestSource,
		"timestamp":          context.Timestamp,
		"labels":             context.Labels,
		"tags":               context.Tags,
		"metrics":            context.Metrics,
		"attributes":         context.Attributes,
		"event_data":         context.EventData,
	}
}
