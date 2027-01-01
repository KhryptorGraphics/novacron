-- Migration: text_user_roles_audit_events
-- Created: 2027-01-01
-- Direction: UP
-- Description: users.role becomes TEXT referencing the roles catalog (000004),
-- so every catalog and custom role can be assigned; the user_role enum held
-- only admin/operator/viewer. audit_logs takes the shape the persistent audit
-- storage (backend/core/audit DatabaseAuditStorage) writes, and security_scans
-- holds vulnerability scan records (backend/api/security); until now audit
-- events and scans lived in memory and were lost on restart.

-- The enum's values must exist in the catalog before the reference does (the
-- RBAC API could delete them).
INSERT INTO roles (id, name, description, permissions) VALUES
    ('admin', 'Administrator', 'Administrative access to platform and security surfaces',
        '["read","write","delete","admin","audit.read","monitoring.read","rbac.manage","security.read","security.write","vm.console","vm.manage"]'::jsonb),
    ('operator', 'Operator', 'Operational access to consoles and runtime controls',
        '["read","monitoring.read","security.read","vm.console","vm.manage"]'::jsonb),
    ('viewer', 'Viewer', 'Read-only access to monitoring and security telemetry',
        '["read","monitoring.read","security.read"]'::jsonb)
ON CONFLICT (id) DO NOTHING;

ALTER TABLE users ALTER COLUMN role DROP DEFAULT;
ALTER TABLE users ALTER COLUMN role TYPE TEXT USING role::text;
ALTER TABLE users ALTER COLUMN role SET DEFAULT 'viewer';
ALTER TABLE users ADD CONSTRAINT users_role_fkey FOREIGN KEY (role) REFERENCES roles (id);
DROP TYPE user_role;

-- Audit rows keep the acting user id after that account is deleted, and hold
-- free-form resource ids (role names, scan and event ids).
ALTER TABLE audit_logs DROP CONSTRAINT audit_logs_user_id_fkey;
ALTER TABLE audit_logs
    ALTER COLUMN user_id TYPE TEXT USING user_id::text,
    ALTER COLUMN resource_id TYPE TEXT USING resource_id::text,
    ALTER COLUMN resource_type TYPE TEXT,
    ADD COLUMN event_type  TEXT NOT NULL DEFAULT '',
    ADD COLUMN actor       TEXT NOT NULL DEFAULT '',
    ADD COLUMN result      TEXT NOT NULL DEFAULT '',
    ADD COLUMN user_agent  TEXT NOT NULL DEFAULT '',
    ADD COLUMN request_id  TEXT NOT NULL DEFAULT '',
    ADD COLUMN error_msg   TEXT NOT NULL DEFAULT '',
    ADD COLUMN sensitivity TEXT NOT NULL DEFAULT '',
    ADD COLUMN tenant_id   TEXT NOT NULL DEFAULT '',
    ADD COLUMN session_id  TEXT NOT NULL DEFAULT '',
    ADD COLUMN user_role   TEXT NOT NULL DEFAULT '';
CREATE INDEX idx_audit_logs_event_type ON audit_logs (event_type, created_at DESC);

CREATE TABLE security_scans (
    id           TEXT PRIMARY KEY,
    node_id      TEXT NOT NULL,
    status       TEXT NOT NULL CHECK (status IN ('started', 'completed', 'failed')),
    targets      JSONB NOT NULL,
    scan_types   JSONB NOT NULL,
    results      JSONB,
    error        TEXT NOT NULL DEFAULT '',
    started_at   TIMESTAMPTZ NOT NULL,
    completed_at TIMESTAMPTZ
);
CREATE INDEX idx_security_scans_node_started ON security_scans (node_id, started_at DESC);
