package partition

import (
	"errors"
	"path/filepath"
	"testing"

	"github.com/khryptorgraphics/novacron/backend/core/network/dwcp/onnxinfer"
)

// fixtureQNetwork has the trained network's shapes (state [1,20], Q-values
// [1,15]) and always rates action 7 highest at 0.9. Regenerate with
// onnxinfer/testdata/gen_models.py.
var fixtureQNetwork = filepath.Join("..", "onnxinfer", "testdata", "dqn_bias_20x15.onnx")

// requireONNX skips when ONNX Runtime is not usable in this process (no cgo,
// or no libonnxruntime 1.31 or newer at onnxinfer.LibraryPath(); set
// NOVACRON_ONNXRUNTIME_LIB).
func requireONNX(t testing.TB) {
	t.Helper()
	m, err := onnxinfer.Load(fixtureQNetwork)
	if errors.Is(err, onnxinfer.ErrUnavailable) {
		t.Skipf("ONNX Runtime not usable here (set %s): %v", onnxinfer.LibraryEnv, err)
	}
	if err != nil {
		t.Fatalf("loading %s: %v", fixtureQNetwork, err)
	}
	_ = m.Close()
}

func TestDQNAgentExploitsQNetwork(t *testing.T) {
	requireONNX(t)
	agent, err := NewDQNAgent(fixtureQNetwork)
	if err != nil {
		t.Fatalf("NewDQNAgent: %v", err)
	}
	defer agent.Destroy()
	if !agent.HasModel() {
		t.Fatal("agent did not load the Q-network")
	}
	agent.epsilon = 0 // always exploit

	state := NewEnvironmentState()
	state.TaskSize = 1 << 20
	decision, err := agent.SelectAction(state)
	if err != nil {
		t.Fatalf("SelectAction: %v", err)
	}
	if decision.Action != 7 || decision.QValue < 0.899 || decision.QValue > 0.901 {
		t.Fatalf("action %d with Q %v, want action 7 with Q 0.9 from the network",
			decision.Action, decision.QValue)
	}
	if decision.ExplorationUsed {
		t.Fatal("epsilon 0 must not explore")
	}
	total := 0
	for _, c := range decision.ChunkSizes {
		total += c
	}
	if total != state.TaskSize {
		t.Fatalf("chunks sum to %d, want %d", total, state.TaskSize)
	}
}

func TestDQNAgentWithoutModelUsesHeuristic(t *testing.T) {
	agent, err := NewDQNAgent(filepath.Join(t.TempDir(), "absent.onnx"))
	if err != nil {
		t.Fatalf("NewDQNAgent must not fail on a missing model: %v", err)
	}
	defer agent.Destroy()
	if agent.HasModel() {
		t.Fatal("HasModel with no model file")
	}
	agent.epsilon = 0

	state := NewEnvironmentState()
	state.StreamBandwidth = [4]float64{100, 80, 120, 90}
	state.StreamLatency = [4]float64{10, 15, 8, 12}
	state.StreamCongestion = [4]float64{0.1, 0.3, 0.05, 0.2}
	state.StreamSuccessRate = [4]float64{0.95, 0.90, 0.98, 0.92}
	state.TaskSize = 1000
	decision, err := agent.SelectAction(state)
	if err != nil {
		t.Fatalf("SelectAction: %v", err)
	}
	if decision.Action != Action(2) {
		t.Fatalf("heuristic picked action %d, want stream 2 (best bandwidth/latency)", decision.Action)
	}
}

func TestDQNAgentLoadModelSwapsAndKeepsOldOnFailure(t *testing.T) {
	requireONNX(t)
	agent, err := NewDQNAgent(filepath.Join(t.TempDir(), "absent.onnx"))
	if err != nil {
		t.Fatalf("NewDQNAgent: %v", err)
	}
	defer agent.Destroy()

	if err := agent.LoadModel(fixtureQNetwork); err != nil {
		t.Fatalf("LoadModel: %v", err)
	}
	if err := agent.LoadModel(filepath.Join(t.TempDir(), "absent.onnx")); err == nil {
		t.Fatal("LoadModel of a missing file succeeded")
	}
	if !agent.HasModel() {
		t.Fatal("a failed LoadModel dropped the working model")
	}
	agent.epsilon = 0
	decision, err := agent.SelectAction(NewEnvironmentState())
	if err != nil || decision.Action != 7 {
		t.Fatalf("after reload: action %v err %v, want action 7", decision, err)
	}
}

func TestDQNAgentRejectsWrongOutputWidth(t *testing.T) {
	requireONNX(t)
	// A model that is not a [1,20]->[1,15] Q-network must make inference
	// fail (so SelectAction falls back) instead of indexing past the end.
	agent, err := NewDQNAgent(filepath.Join("..", "onnxinfer", "testdata", "last_step_10x6.onnx"))
	if err != nil {
		t.Fatalf("NewDQNAgent: %v", err)
	}
	defer agent.Destroy()
	if _, err := agent.runInference(make([]float32, 20)); err == nil {
		t.Fatal("runInference accepted a model that is not a 15-action Q-network")
	}
}
