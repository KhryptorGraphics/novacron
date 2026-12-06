-- Migration: session_refresh_tokens
-- Direction: DOWN
-- Reverts the refresh-token/revocation columns and restores `token` NOT NULL.
-- Sessions created after the UP migration hold a NULL token (the raw access
-- token is never stored) and cannot be represented in the old schema; they
-- are deleted, which signs those users out. Sessions are login state, not
-- records: the users sign in again.

DROP INDEX IF EXISTS idx_sessions_expires_at;
DROP INDEX IF EXISTS idx_sessions_user_active;
DROP INDEX IF EXISTS idx_sessions_previous_refresh_token_hash;
DROP INDEX IF EXISTS idx_sessions_refresh_token_hash;
ALTER TABLE sessions DROP COLUMN IF EXISTS last_accessed_at;
ALTER TABLE sessions DROP COLUMN IF EXISTS revoked_at;
ALTER TABLE sessions DROP COLUMN IF EXISTS previous_refresh_token_hash;
ALTER TABLE sessions DROP COLUMN IF EXISTS refresh_token_hash;

DELETE FROM sessions WHERE token IS NULL;
ALTER TABLE sessions ALTER COLUMN token SET NOT NULL;

COMMENT ON COLUMN sessions.expires_at IS NULL;
