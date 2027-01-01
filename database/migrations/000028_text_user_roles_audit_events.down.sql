-- Migration: text_user_roles_audit_events
-- Direction: DOWN
-- Audit rows survive; values the 000001 column types cannot hold become NULL.
-- Scan history is dropped.

DROP TABLE IF EXISTS security_scans;
DROP INDEX IF EXISTS idx_audit_logs_event_type;
ALTER TABLE audit_logs
    DROP COLUMN event_type,
    DROP COLUMN actor,
    DROP COLUMN result,
    DROP COLUMN user_agent,
    DROP COLUMN request_id,
    DROP COLUMN error_msg,
    DROP COLUMN sensitivity,
    DROP COLUMN tenant_id,
    DROP COLUMN session_id,
    DROP COLUMN user_role;
UPDATE audit_logs SET user_id = NULL
    WHERE user_id IS NOT NULL AND user_id NOT IN (SELECT id::text FROM users);
UPDATE audit_logs SET resource_id = NULL
    WHERE resource_id !~ '^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$';
ALTER TABLE audit_logs
    ALTER COLUMN resource_type TYPE VARCHAR(50) USING left(resource_type, 50),
    ALTER COLUMN user_id TYPE UUID USING user_id::uuid,
    ALTER COLUMN resource_id TYPE UUID USING resource_id::uuid;
ALTER TABLE audit_logs ADD CONSTRAINT audit_logs_user_id_fkey
    FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE SET NULL;

-- Roles the enum cannot hold collapse as the server mapped them before 000028:
-- super-admin to admin, everything else to viewer.
ALTER TABLE users DROP CONSTRAINT users_role_fkey;
UPDATE users SET role = CASE role WHEN 'super-admin' THEN 'admin' ELSE 'viewer' END
    WHERE role NOT IN ('admin', 'operator', 'viewer');
CREATE TYPE user_role AS ENUM ('admin', 'operator', 'viewer');
ALTER TABLE users ALTER COLUMN role DROP DEFAULT;
ALTER TABLE users ALTER COLUMN role TYPE user_role USING role::user_role;
ALTER TABLE users ALTER COLUMN role SET DEFAULT 'viewer';
