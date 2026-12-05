package main

import (
	"context"
	"database/sql"
	"os"
	"time"

	core_vm "github.com/khryptorgraphics/novacron/backend/core/vm"
)

// Continuous vCPU metering. The rate card prices vCPU hours, but until now
// nothing wrote vcpu_seconds while a guest ran: the existing rows came from
// stop/delete transitions reconstructed from row timestamps. This loop samples
// the manager's live KVM guests every interval and books the elapsed vCPU-seconds
// to the VM's organization, so a long-running guest bills continuously and a
// node crash loses at most one interval rather than the whole residency.
//
// Process VMs are excluded on purpose: fabric jobs are billed in job_seconds
// (maybeMeterJobOnce), and double-counting the same wall time as both a job and
// a vCPU residency would invent revenue.

// meteredVM is one running guest to bill for.
type meteredVM struct {
	ID    string
	VCPUs int
	OrgID string
}

// vcpuMeterInterval is how often the meter runs: NOVACRON_VCPU_METER_INTERVAL
// as a Go duration, defaulting to 60s; anything under 10s is raised to 10s so a
// typo cannot turn billing into a busy loop of DB writes.
func vcpuMeterInterval() time.Duration {
	raw := os.Getenv("NOVACRON_VCPU_METER_INTERVAL")
	if raw == "" {
		return 60 * time.Second
	}
	d, err := time.ParseDuration(raw)
	if err != nil || d <= 0 {
		return 60 * time.Second
	}
	if d < 10*time.Second {
		return 10 * time.Second
	}
	return d
}

// runningKVMGuests lists this node's running KVM guests with their vCPU count
// and billing organization.
func runningKVMGuests(ctx context.Context, db *sql.DB, vmManager *core_vm.VMManager) []meteredVM {
	if vmManager == nil {
		return nil
	}
	var out []meteredVM
	for _, vm := range vmManager.ListVMs() {
		cfg := vm.Config()
		if cfg.Type != core_vm.VMTypeKVM || vm.State() != core_vm.StateRunning {
			continue
		}
		out = append(out, meteredVM{
			ID:    vm.ID(),
			VCPUs: vcpusOrDefault(cfg.VCPUs),
			OrgID: usageOrgForVM(ctx, db, vm.ID()),
		})
	}
	return out
}

// meterVCPUOnce books one interval of vCPU-seconds for every running guest.
// record is the persistence function (recordUsageEvent in production, a
// collector in tests) so the arithmetic is testable without a database.
func meterVCPUOnce(ctx context.Context, db *sql.DB, vms []meteredVM, elapsed time.Duration, record func(context.Context, *sql.DB, usageEvent)) {
	if record == nil {
		return
	}
	seconds := elapsed.Seconds()
	if seconds <= 0 {
		return
	}
	now := time.Now().UTC()
	for _, vm := range vms {
		record(ctx, db, usageEvent{
			OrganizationID: vm.OrgID,
			EventType:      "vcpu_seconds",
			VMID:           vm.ID,
			SourceNodeID:   selfNodeID(),
			Quantity:       float64(vm.VCPUs) * seconds,
			Unit:           "vcpu_seconds",
			OccurredAt:     now,
		})
	}
}

// startVCPUMeter runs the meter until ctx is done. Each tick measures the real
// gap since the previous sample, so a slow tick (or a paused scheduler) bills
// the elapsed time rather than a fixed interval.
func startVCPUMeter(ctx context.Context, db *sql.DB, vmManager *core_vm.VMManager) {
	interval := vcpuMeterInterval()
	ticker := time.NewTicker(interval)
	defer ticker.Stop()
	last := time.Now()
	for {
		select {
		case <-ctx.Done():
			return
		case <-ticker.C:
			now := time.Now()
			elapsed := now.Sub(last)
			last = now
			meterVCPUOnce(ctx, db, runningKVMGuests(ctx, db, vmManager), elapsed, recordUsageEvent)
		}
	}
}
