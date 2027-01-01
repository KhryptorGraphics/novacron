package policy

import (
	"testing"
)

// TestParseRuleParsesTheRuleDSL: ParseRule uses the real rule parser (rule
// name/type, conditions, actions, properties) instead of returning an empty
// stub, and rejects a malformed rule.
func TestParseRuleParsesTheRuleDSL(t *testing.T) {
	parser := NewDefaultPolicyParser()

	rule, err := parser.ParseRule("rule \"busy\" type placement\nwhen cpu_usage > 0.8\nthen scale up by 2\npriority: 5\n")
	if err != nil {
		t.Fatalf("ParseRule: %v", err)
	}
	if rule.Name != "busy" || rule.Type != RuleTypePlacement {
		t.Fatalf("name=%q type=%q", rule.Name, rule.Type)
	}
	if len(rule.Conditions) != 1 || rule.Conditions[0].Field != "cpu_usage" || rule.Conditions[0].Operator != OperatorGreaterThan {
		t.Fatalf("conditions = %+v", rule.Conditions)
	}
	if len(rule.Actions) != 1 || rule.Actions[0].Type != ActionTypeScale {
		t.Fatalf("actions = %+v", rule.Actions)
	}
	if rule.Priority != 5 {
		t.Fatalf("priority = %d, want 5", rule.Priority)
	}

	if _, err := parser.ParseRule("no rule here at all\n"); err == nil {
		t.Fatal("ParseRule accepted input with no rule")
	}
	if _, err := parser.ParseRule("rule \"unclosed\" type x\nwhen cpu_usage > 0.8\n);\n"); err == nil {
		t.Fatal("ParseRule accepted unbalanced delimiters")
	}
}
