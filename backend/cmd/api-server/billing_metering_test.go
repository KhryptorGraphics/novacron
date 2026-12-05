package main

import (
	"context"
	"database/sql"
	"sort"
	"testing"
	"time"
)

// TestMeterVCPUOnce pins the metering arithmetic: quantity is vCPUs times the
// elapsed seconds, attributed to the guest's own organization, tagged with the
// VM id and this node, and one event per running guest.
func TestMeterVCPUOnce(t *testing.T) {
	var got []usageEvent
	record := func(_ context.Context, _ *sql.DB, ev usageEvent) { got = append(got, ev) }

	vms := []meteredVM{
		{ID: "vm-a", VCPUs: 2, OrgID: "org-a"},
		{ID: "vm-b", VCPUs: 1, OrgID: "org-b"},
	}
	meterVCPUOnce(context.Background(), nil, vms, 60*time.Second, record)

	if len(got) != 2 {
		t.Fatalf("events = %d, want 2", len(got))
	}
	sort.Slice(got, func(i, j int) bool { return got[i].VMID < got[j].VMID })

	want := []struct {
		vmid   string
		org    string
		qty    float64
		metric string
	}{
		{"vm-a", "org-a", 120, "vcpu_seconds"},
		{"vm-b", "org-b", 60, "vcpu_seconds"},
	}
	for i, w := range want {
		ev := got[i]
		if ev.VMID != w.vmid {
			t.Errorf("event %d vm_id = %q, want %q", i, ev.VMID, w.vmid)
		}
		if ev.OrganizationID != w.org {
			t.Errorf("event %d organization = %q, want %q", i, ev.OrganizationID, w.org)
		}
		if ev.Quantity != w.qty {
			t.Errorf("event %d quantity = %v, want %v", i, ev.Quantity, w.qty)
		}
		if ev.EventType != "vcpu_seconds" || ev.Unit != w.metric {
			t.Errorf("event %d type/unit = %q/%q, want vcpu_seconds/%q", i, ev.EventType, ev.Unit, w.metric)
		}
		if ev.SourceNodeID != selfNodeID() {
			t.Errorf("event %d source_node_id = %q, want %q", i, ev.SourceNodeID, selfNodeID())
		}
	}

	// A zero or negative elapsed never books anything.
	got = nil
	meterVCPUOnce(context.Background(), nil, vms, 0, record)
	if len(got) != 0 {
		t.Fatalf("zero elapsed booked %d events, want 0", len(got))
	}
}

// TestVCPUMeterInterval pins the knob: default 60s, env override honored,
// and a sub-10s value clamped up to 10s so billing cannot busy-loop.
func TestVCPUMeterInterval(t *testing.T) {
	t.Setenv("NOVACRON_VCPU_METER_INTERVAL", "")
	if got := vcpuMeterInterval(); got != 60*time.Second {
		t.Fatalf("unset: %v, want 60s", got)
	}
	t.Setenv("NOVACRON_VCPU_METER_INTERVAL", "30s")
	if got := vcpuMeterInterval(); got != 30*time.Second {
		t.Fatalf("30s: %v, want 30s", got)
	}
	t.Setenv("NOVACRON_VCPU_METER_INTERVAL", "5s")
	if got := vcpuMeterInterval(); got != 10*time.Second {
		t.Fatalf("5s: %v, want the 10s floor", got)
	}
	t.Setenv("NOVACRON_VCPU_METER_INTERVAL", "garbage")
	if got := vcpuMeterInterval(); got != 60*time.Second {
		t.Fatalf("garbage: %v, want 60s", got)
	}
}
