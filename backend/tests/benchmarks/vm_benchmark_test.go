package benchmarks

import (
	"context"
	"fmt"
	"sync/atomic"
	"testing"

	"github.com/khryptorgraphics/novacron/backend/core/vm"
)

// BenchmarkVMCreation benchmarks VM creation performance
func BenchmarkVMCreation(b *testing.B) {
	config := vm.VMConfig{
		ID:        "benchmark-vm",
		Name:      "benchmark",
		Command:   "/bin/true",
		Args:      []string{},
		CPUShares: 1024,
		MemoryMB:  512,
		RootFS:    "/tmp",
	}

	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		vm, err := vm.NewVM(config)
		if err != nil {
			b.Fatalf("Failed to create VM: %v", err)
		}
		vm.Cleanup()
	}
}

// BenchmarkVMManagerOperations benchmarks VM manager operations
// benchManagerConfig keeps the process driver's state in a temporary
// directory instead of /var/lib/novacron, so the benchmarks run unprivileged.
func benchManagerConfig(b *testing.B) vm.VMManagerConfig {
	config := vm.DefaultVMManagerConfig()
	config.Drivers[vm.VMTypeProcess] = vm.VMDriverConfigManager{
		Enabled: true,
		Config:  map[string]interface{}{"base_path": b.TempDir()},
	}
	return config
}

func BenchmarkVMManagerOperations(b *testing.B) {
	// Create VM manager
	manager, err := vm.NewVMManager(benchManagerConfig(b))
	if err != nil {
		b.Fatalf("Failed to create VM manager: %v", err)
	}

	err = manager.Start()
	if err != nil {
		b.Fatalf("Failed to start VM manager: %v", err)
	}
	defer manager.Stop()

	ctx := context.Background()

	// Benchmark VM creation through manager
	b.Run("CreateVM", func(b *testing.B) {
		b.ResetTimer()
		for i := 0; i < b.N; i++ {
			vmConfig := vm.VMConfig{
				ID:        fmt.Sprintf("benchmark-vm-%d", i),
				Name:      fmt.Sprintf("benchmark-%d", i),
				Command:   "/bin/true",
				Args:      []string{},
				CPUShares: 1024,
				MemoryMB:  512,
				RootFS:    "/tmp",
				// CreateVM requires an owner and tenant on every request.
				Type:     vm.VMTypeProcess,
				OwnerID:  "benchmark-owner",
				TenantID: "benchmark-tenant",
			}

			vm, err := manager.CreateVM(ctx, vm.CreateVMRequest{Name: vmConfig.Name, Spec: vmConfig})
			if err != nil {
				b.Fatalf("Failed to create VM: %v", err)
			}

			// Clean up
			manager.DeleteVM(ctx, vm.ID())
		}
	})

	// Benchmark VM listing
	b.Run("ListVMs", func(b *testing.B) {
		// Create some VMs first
		for i := 0; i < 10; i++ {
			vmConfig := vm.VMConfig{
				ID:        fmt.Sprintf("list-test-vm-%d", i),
				Name:      fmt.Sprintf("list-test-%d", i),
				Command:   "/bin/true",
				Args:      []string{},
				CPUShares: 1024,
				MemoryMB:  512,
				RootFS:    "/tmp",
				// CreateVM requires an owner and tenant on every request.
				Type:     vm.VMTypeProcess,
				OwnerID:  "benchmark-owner",
				TenantID: "benchmark-tenant",
			}
			manager.CreateVM(ctx, vm.CreateVMRequest{Name: vmConfig.Name, Spec: vmConfig})
		}

		b.ResetTimer()
		for i := 0; i < b.N; i++ {
			vms := manager.ListVMs()
			_ = vms // Use the result to avoid optimization
		}

		// Clean up
		for i := 0; i < 10; i++ {
			vmID := fmt.Sprintf("list-test-vm-%d", i)
			manager.DeleteVM(ctx, vmID)
		}
	})
}

// BenchmarkConcurrentVMOperations benchmarks concurrent VM operations
func BenchmarkConcurrentVMOperations(b *testing.B) {
	manager, err := vm.NewVMManager(benchManagerConfig(b))
	if err != nil {
		b.Fatalf("Failed to create VM manager: %v", err)
	}

	err = manager.Start()
	if err != nil {
		b.Fatalf("Failed to start VM manager: %v", err)
	}
	defer manager.Stop()

	ctx := context.Background()

	// Goroutines share one counter: per-goroutine counters would give
	// parallel workers the same VM ids and they would delete each other's VMs.
	var seq atomic.Int64
	b.RunParallel(func(pb *testing.PB) {
		for pb.Next() {
			i := seq.Add(1)
			vmConfig := vm.VMConfig{
				ID:        fmt.Sprintf("concurrent-vm-%d", i),
				Name:      fmt.Sprintf("concurrent-%d", i),
				Command:   "/bin/true",
				Args:      []string{},
				CPUShares: 1024,
				MemoryMB:  512,
				RootFS:    "/tmp",
				// CreateVM requires an owner and tenant on every request.
				Type:     vm.VMTypeProcess,
				OwnerID:  "benchmark-owner",
				TenantID: "benchmark-tenant",
			}

			vm, err := manager.CreateVM(ctx, vm.CreateVMRequest{Name: vmConfig.Name, Spec: vmConfig})
			if err != nil {
				b.Errorf("Failed to create VM: %v", err)
				continue
			}

			// Clean up immediately
			manager.DeleteVM(ctx, vm.ID())
		}
	})
}
