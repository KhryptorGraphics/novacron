package migration

import (
	"fmt"
	"testing"
	"time"
)

// A caller polling a migration's status after it ended must still see the
// outcome; the monitor used to drop the record and answer "not found".
func TestMonitorStatusSurvivesCompletion(t *testing.T) {
	m := NewMigrationMonitor()
	defer m.Close()

	for _, tc := range []struct {
		id      string
		success bool
		want    string
	}{
		{"mig-ok", true, "completed"},
		{"mig-bad", false, "failed"},
	} {
		if err := m.StartMonitoring(tc.id, "vm-1", "vm", "a", "b", "live"); err != nil {
			t.Fatalf("StartMonitoring(%s): %v", tc.id, err)
		}
		if err := m.CompleteMigration(tc.id, tc.success, 10*time.Millisecond); err != nil {
			t.Fatalf("CompleteMigration(%s): %v", tc.id, err)
		}
		status, err := m.GetMigrationStatus(tc.id)
		if err != nil {
			t.Fatalf("GetMigrationStatus(%s) after completion: %v", tc.id, err)
		}
		if status["status"] != tc.want {
			t.Errorf("status of %s = %v, want %s", tc.id, status["status"], tc.want)
		}
	}
}

func TestMonitorFinishedMigrationsAreBounded(t *testing.T) {
	m := NewMigrationMonitor()
	defer m.Close()

	for i := 0; i <= maxFinishedMigrations; i++ {
		id := fmt.Sprintf("mig-%d", i)
		if err := m.StartMonitoring(id, "vm", "vm", "a", "b", "live"); err != nil {
			t.Fatal(err)
		}
		if err := m.CompleteMigration(id, true, 0); err != nil {
			t.Fatal(err)
		}
	}
	if _, err := m.GetMigrationStatus("mig-0"); err == nil {
		t.Error("oldest finished migration should have been evicted")
	}
	if _, err := m.GetMigrationStatus(fmt.Sprintf("mig-%d", maxFinishedMigrations)); err != nil {
		t.Errorf("newest finished migration missing: %v", err)
	}
}
