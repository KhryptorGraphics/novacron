-- Migration: payout_paying_totp_step
-- Created: 2026-12-05
-- Direction: DOWN
-- Description: Removes the TOTP replay step and the 'paying' payout status.
-- The old schema has no state for a payout whose transfer call may or may not
-- have reached Stripe: such rows go back to 'accrued' and must be checked
-- against the Stripe dashboard (transfer_group = payout id) before anyone
-- pays them again.

ALTER TABLE user_two_factor DROP COLUMN last_step;

COMMENT ON COLUMN marketplace_payouts.status IS NULL;
UPDATE marketplace_payouts SET status = 'accrued' WHERE status = 'paying';
ALTER TABLE marketplace_payouts DROP CONSTRAINT marketplace_payouts_status_check;
ALTER TABLE marketplace_payouts ADD CONSTRAINT marketplace_payouts_status_check
    CHECK (status IN ('accrued', 'paid'));
