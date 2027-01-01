package vm

import (
	"context"
	"testing"
	"time"
)

// TestRestartVMEmitsRestartedEvent: a successful restart emits
// VMEventRestarted (after the stop/start pair), so listeners see the restart
// as one event. Listeners are called from their own goroutines, so the test
// waits on a channel instead of reading a slice.
func TestRestartVMEmitsRestartedEvent(t *testing.T) {
	m, err := NewVMManager(VMManagerConfig{})
	if err != nil {
		t.Fatalf("NewVMManager: %v", err)
	}
	defer m.Shutdown()

	vm, err := NewVM(VMConfig{ID: "restart-event", Name: "restart-event", Type: VMTypeProcess, Command: "/bin/true"})
	if err != nil {
		t.Fatalf("NewVM: %v", err)
	}
	vm.SetState(StateRunning)

	restarted := make(chan struct{}, 1)
	m.AddEventListener(VMEventFunc(func(e VMEvent) {
		if e.Type == VMEventRestarted {
			select {
			case restarted <- struct{}{}:
			default:
			}
		}
	}))

	stub := &CoreStubDriver{}
	if _, err := m.restartVM(context.Background(), vm, stub); err != nil {
		t.Fatalf("restartVM: %v", err)
	}

	select {
	case <-restarted:
	case <-time.After(2 * time.Second):
		t.Fatal("restartVM did not emit VMEventRestarted")
	}
}

// VMEventFunc adapts a function to VMManagerEventListener.
type VMEventFunc func(VMEvent)

func (f VMEventFunc) OnVMEvent(e VMEvent) { f(e) }
