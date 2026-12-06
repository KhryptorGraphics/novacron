-- Migration: payout_paying_totp_step
-- Created: 2026-12-05
-- Direction: UP
-- Description: Two guards against double effects (SecBackend M1, L2).
--
-- marketplace_payouts gains the status 'paying': the api-server commits it
-- before it calls Stripe's transfer API, so a concurrent or retried pay of the
-- same payout cannot send a second transfer.
--
-- user_two_factor.last_step records the last accepted TOTP time step; a code
-- for that step or an earlier one is refused, so an observed code cannot be
-- replayed inside its validity window. 0 means no code accepted yet.

ALTER TABLE marketplace_payouts DROP CONSTRAINT marketplace_payouts_status_check;
ALTER TABLE marketplace_payouts ADD CONSTRAINT marketplace_payouts_status_check
    CHECK (status IN ('accrued', 'paying', 'paid'));

ALTER TABLE user_two_factor ADD COLUMN last_step BIGINT NOT NULL DEFAULT 0;

COMMENT ON COLUMN marketplace_payouts.status IS 'accrued, then paying (committed before the transfer call), then paid.';
COMMENT ON COLUMN user_two_factor.last_step IS 'Last accepted TOTP time step (unix time / period); codes for this step or earlier are refused. 0: none yet.';
