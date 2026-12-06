# auth

Authentication and authorization code for NovaCron.

## Used by the api-server

`backend/cmd/api-server` imports only these parts:

- `SimpleAuthManager` (`simple_auth_manager.go`, `auth_user.go`): password
  login against the `users` table (bcrypt), JWT issue/validation with
  `AUTH_SECRET`, roles and tenant from the user row.
- `TwoFactorService` (`two_factor_service.go`): TOTP enrolment and
  verification, backup codes, step-up checks.
- `EmailService` (`email_service.go`): SMTP delivery of verification and
  reset mail.

## Library code not wired into the server

These compile and have unit tests but no server route calls them:
`JWTService`, `OAuth2Service`, `EncryptionService`, `PasswordSecurityService`,
`ZeroTrustNetworkService`, `ComplianceService`, the Postgres role and tenant
stores, the Redis session store and token revocation, `InMemoryAuditService`.

`ComplianceService` maps a few automatable checks (roles configured,
encryption settings, audit logging) onto control IDs named after SOC 2, GDPR,
HIPAA, PCI-DSS, ISO 27001 and NIST. Controls without an automatable signal
(personnel, training, physical access) are reported as not tested or exempt.
Its output is not a certification or an audit, and NovaCron makes no
compliance claim for any of those frameworks.
