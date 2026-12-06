package main

import (
	"context"
	"database/sql"
	"errors"
	"testing"
)

// Real-Postgres checks of the SQL added by the hardening work (sqlmock does
// not execute SQL). openTestDB skips when no Postgres is reachable
// (FABRIC_PG* variables, see cluster_identity_test.go).

func TestSelfServiceAccountAgainstPostgres(t *testing.T) {
	db := openTestDB(t)
	ctx := context.Background()
	user, err := createSelfServiceAccount(ctx, db, "dana", "dana@example.com", strongPassword)
	if err != nil {
		t.Fatalf("createSelfServiceAccount: %v", err)
	}
	var role, orgID, slug string
	if err := db.QueryRow(`SELECT u.role::text, u.organization_id::text, o.slug FROM users u JOIN organizations o ON o.id = u.organization_id WHERE u.id = $1`, user.ID).
		Scan(&role, &orgID, &slug); err != nil {
		t.Fatal(err)
	}
	if role != "viewer" || orgID == defaultOrganizationID || orgID != user.TenantID {
		t.Fatalf("role=%s org=%s (user.TenantID=%s)", role, orgID, user.TenantID)
	}
	if _, err := createSelfServiceAccount(ctx, db, "dana2", "dana@example.com", strongPassword); !errors.Is(err, errAccountExists) {
		t.Fatalf("duplicate email: %v", err)
	}
	var orgs int
	if err := db.QueryRow(`SELECT count(*) FROM organizations WHERE name LIKE 'dana%'`).Scan(&orgs); err != nil || orgs != 1 {
		t.Fatalf("failed signup left an organization behind: %d %v", orgs, err)
	}
}

func TestBootstrapAdminAgainstPostgres(t *testing.T) {
	db := openTestDB(t)
	ctx := context.Background()
	cfg := testBootstrapConfig(t)
	created, err := bootstrapAdmin(ctx, db, cfg)
	if err != nil || !created {
		t.Fatalf("first boot: created=%v err=%v", created, err)
	}
	var role, org, status string
	var verified bool
	if err := db.QueryRow(`SELECT role::text, organization_id::text, status::text, email_verified FROM users WHERE email = $1`, cfg.BootstrapAdminEmail).
		Scan(&role, &org, &status, &verified); err != nil {
		t.Fatal(err)
	}
	if role != "admin" || org != defaultOrganizationID || status != "active" || !verified {
		t.Fatalf("bootstrap admin row: %s %s %s %v", role, org, status, verified)
	}
	if created, err := bootstrapAdmin(ctx, db, cfg); err != nil || created {
		t.Fatalf("second boot must not add an admin: created=%v err=%v", created, err)
	}
	var admins int
	if err := db.QueryRow(`SELECT count(*) FROM users WHERE role = 'admin'`).Scan(&admins); err != nil || admins != 1 {
		t.Fatalf("admins=%d err=%v", admins, err)
	}
}

// TestLatestVMMetricsAgainstPostgres: both vm_metrics reads return percent
// values (memory_percent), the newest sample first, and NULL stays NULL for
// the nullable variant.
func TestLatestVMMetricsAgainstPostgres(t *testing.T) {
	db := openTestDB(t)
	const vmID = "aaaaaaaa-0000-4000-8000-000000000001"
	if _, err := db.Exec(`INSERT INTO vms (id, name, state, cpu_cores, memory_mb, disk_gb, node_id) VALUES ($1, 'metrics', 'running', 1, 512, 1, 'itest-node')`, vmID); err != nil {
		t.Fatal(err)
	}
	if _, err := db.Exec(`INSERT INTO vm_metrics (vm_id, cpu_usage, memory_usage, memory_percent, timestamp) VALUES
		($1, 10, 1000, 20, NOW() - interval '1 minute'),
		($1, NULL, 268435456, 50, NOW())`, vmID); err != nil {
		t.Fatal(err)
	}
	var cpu, mem float64
	if err := db.QueryRow(sqlLatestVMMetrics, vmID).Scan(&cpu, &mem); err != nil {
		t.Fatal(err)
	}
	if cpu != 0 || mem != 50 {
		t.Fatalf("sqlLatestVMMetrics: cpu=%v mem=%v, want 0 and 50 (percent, newest sample)", cpu, mem)
	}
	// /monitoring/vms joins each VM of the page to its newest sample; a VM
	// without samples keeps NULL metrics, and the page is newest VM first.
	const bareVM = "aaaaaaaa-0000-4000-8000-000000000002"
	if _, err := db.Exec(`INSERT INTO vms (id, name, state, cpu_cores, memory_mb, disk_gb, node_id, created_at) VALUES ($1, 'bare', 'stopped', 1, 512, 1, 'itest-node', NOW() + interval '1 second')`, bareVM); err != nil {
		t.Fatal(err)
	}
	rows, err := db.Query(sqlMonitoringVMsAll, 10, 0)
	if err != nil {
		t.Fatal(err)
	}
	defer rows.Close()
	type row struct {
		id       string
		cpu, mem sql.NullFloat64
	}
	var got []row
	for rows.Next() {
		var r row
		var name, state string
		if err := rows.Scan(&r.id, &name, &state, &r.cpu, &r.mem); err != nil {
			t.Fatal(err)
		}
		got = append(got, r)
	}
	if err := rows.Err(); err != nil {
		t.Fatal(err)
	}
	if len(got) != 2 || got[0].id != bareVM || got[0].cpu.Valid || got[0].mem.Valid {
		t.Fatalf("sqlMonitoringVMsAll: want the sample-less VM first with NULL metrics, got %+v", got)
	}
	if got[1].id != vmID || got[1].cpu.Valid || !got[1].mem.Valid || got[1].mem.Float64 != 50 {
		t.Fatalf("sqlMonitoringVMsAll: want the newest sample (cpu NULL, mem 50) for %s, got %+v", vmID, got[1])
	}
}
