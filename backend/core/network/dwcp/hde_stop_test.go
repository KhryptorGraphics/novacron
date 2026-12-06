package dwcp

import "testing"

// TestHDEStopRightAfterNew stops engines the moment they are built. The
// cleanup goroutine used to read hde.ctx, which Stop sets to nil, so a Stop
// that ran before the goroutine's first select dereferenced nil (seen on the
// arm64 CI runner) and -race reported the field access.
func TestHDEStopRightAfterNew(t *testing.T) {
	for range 200 {
		hde, err := NewHDE(HDEConfig{})
		if err != nil {
			t.Fatalf("NewHDE: %v", err)
		}
		if err := hde.Stop(); err != nil {
			t.Fatalf("Stop: %v", err)
		}
	}
}
