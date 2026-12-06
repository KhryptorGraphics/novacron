package auth

import (
	"database/sql"
	"database/sql/driver"
	"encoding/json"
	"errors"
	"strings"
	"testing"
	"time"

	"github.com/DATA-DOG/go-sqlmock"
	"github.com/pquerna/otp/totp"
	"golang.org/x/crypto/bcrypt"
)

const testTwoFactorKey = "test-encryption-key"

// capture is a sqlmock argument that records the value it was given.
type capture struct{ v *string }

func (c capture) Match(v driver.Value) bool {
	switch s := v.(type) {
	case string:
		*c.v = s
	case []byte:
		*c.v = string(s)
	default:
		return false
	}
	return true
}

// passwordIs makes step-up accept exactly one password.
func passwordIs(want string) func(string, string) error {
	return func(_, got string) error {
		if got != want {
			return ErrStepUpFailed
		}
		return nil
	}
}

// enrolledInMemory sets up and enables 2FA for user-1 without a database and
// returns the setup and the time step the enabling code used.
func enrolledInMemory(t *testing.T) (*TwoFactorService, *TwoFactorSetupResponse, time.Time) {
	t.Helper()
	svc := NewTwoFactorService("NovaCron", []byte(testTwoFactorKey))
	svc.SetPasswordVerifier(passwordIs("pw"))
	setup, err := svc.SetupTwoFactor("user-1", "user@example.com")
	if err != nil {
		t.Fatalf("setup: %v", err)
	}
	now := time.Now().UTC()
	code, _ := totp.GenerateCode(setup.Secret, now)
	if err := svc.VerifyAndEnable("user-1", code); err != nil {
		t.Fatalf("enable: %v", err)
	}
	return svc, setup, now
}

// nextStepCode is a valid code for the step after at, i.e. one never used.
func nextStepCode(t *testing.T, secret string, at time.Time) string {
	t.Helper()
	code, err := totp.GenerateCode(secret, at.Add(30*time.Second))
	if err != nil {
		t.Fatalf("generate code: %v", err)
	}
	return code
}

// TestTwoFactorSecretsEncryptedAtRest (SecBackend L2): what reaches the
// database is an AES-GCM sealed secret and backup-code digests, never the
// TOTP secret or a usable backup code.
func TestTwoFactorSecretsEncryptedAtRest(t *testing.T) {
	db, mock, err := sqlmock.New()
	if err != nil {
		t.Fatalf("sqlmock: %v", err)
	}
	defer db.Close()
	var storedSecret, storedCodes string
	mock.ExpectQuery("SELECT secret, enabled").WithArgs("user-1").WillReturnError(sql.ErrNoRows)
	mock.ExpectExec("INSERT INTO user_two_factor").
		WithArgs("user-1", capture{&storedSecret}, false, sqlmock.AnyArg(), sqlmock.AnyArg(), capture{&storedCodes},
			"SHA1", 6, 30, int64(0)).
		WillReturnResult(sqlmock.NewResult(0, 1))

	svc := NewTwoFactorService("NovaCron", []byte(testTwoFactorKey), db)
	setup, err := svc.SetupTwoFactor("user-1", "user@example.com")
	if err != nil {
		t.Fatalf("setup: %v", err)
	}
	if !strings.HasPrefix(storedSecret, "enc:v1:") || strings.Contains(storedSecret, setup.Secret) {
		t.Fatalf("stored secret %q is not sealed", storedSecret)
	}
	if got, legacy, err := svc.decryptSecret("user-1", storedSecret); err != nil || legacy || got != setup.Secret {
		t.Fatalf("decrypt = %q %v %v, want the secret", got, legacy, err)
	}
	if _, _, err := svc.decryptSecret("user-2", storedSecret); err == nil {
		t.Fatal("a sealed secret opened for another user id")
	}
	other := NewTwoFactorService("NovaCron", []byte("another-key"))
	if _, _, err := other.decryptSecret("user-1", storedSecret); err == nil {
		t.Fatal("a sealed secret opened with another key")
	}
	var codes []string
	if err := json.Unmarshal([]byte(storedCodes), &codes); err != nil || len(codes) != BackupCodeCount {
		t.Fatalf("stored codes %q (err %v)", storedCodes, err)
	}
	for _, plain := range setup.BackupCodes {
		if strings.Contains(storedCodes, plain) {
			t.Fatalf("backup code %q stored in plaintext", plain)
		}
	}
	for _, c := range codes {
		if !strings.HasPrefix(c, "h1:") {
			t.Fatalf("stored code %q is not a digest", c)
		}
	}
	if err := mock.ExpectationsWereMet(); err != nil {
		t.Fatalf("expectations: %v", err)
	}
}

func twoFactorRow(secret string, enabled bool, codes []string, lastStep int64) *sqlmock.Rows {
	now := time.Now()
	codesJSON, _ := json.Marshal(codes)
	return sqlmock.NewRows([]string{
		"secret", "enabled", "setup_at", "last_used", "backup_codes", "algorithm", "digits", "period", "last_step",
	}).AddRow(secret, enabled, now, now, codesJSON, "SHA1", 6, 30, lastStep)
}

// TestTwoFactorLegacyPlaintextRowConvertedOnRead: a row written in plaintext
// by an earlier release still works and is written back sealed and hashed.
func TestTwoFactorLegacyPlaintextRowConvertedOnRead(t *testing.T) {
	db, mock, err := sqlmock.New()
	if err != nil {
		t.Fatalf("sqlmock: %v", err)
	}
	defer db.Close()
	const legacySecret = "JBSWY3DPEHPK3PXPJBSWY3DPEHPK3PXP"
	mock.ExpectQuery("SELECT secret, enabled, setup_at, last_used, backup_codes").WithArgs("user-1").
		WillReturnRows(twoFactorRow(legacySecret, true, []string{"ABCD1234", "EFGH5678"}, 0))
	var storedSecret, storedCodes string
	mock.ExpectExec("INSERT INTO user_two_factor").
		WithArgs("user-1", capture{&storedSecret}, true, sqlmock.AnyArg(), sqlmock.AnyArg(), capture{&storedCodes},
			"SHA1", 6, 30, int64(0)).
		WillReturnResult(sqlmock.NewResult(0, 1))

	svc := NewTwoFactorService("NovaCron", []byte(testTwoFactorKey), db)
	if !svc.IsEnabled("user-1") {
		t.Fatal("legacy enrollment not loaded")
	}
	if !strings.HasPrefix(storedSecret, "enc:v1:") || strings.Contains(storedCodes, "ABCD1234") {
		t.Fatalf("legacy row written back as %q / %q, want sealed and hashed", storedSecret, storedCodes)
	}
	if n, err := svc.RemainingBackupCodes("user-1"); err != nil || n != 2 {
		t.Fatalf("remaining = %d %v, want 2", n, err)
	}
	// The legacy backup code still verifies (and is consumed).
	mock.ExpectExec("INSERT INTO user_two_factor").WillReturnResult(sqlmock.NewResult(0, 1))
	if ok, err := svc.verifyCode("user-1", "abcd1234", true); err != nil || !ok {
		t.Fatalf("legacy backup code = %v %v, want accepted", ok, err)
	}
	if err := mock.ExpectationsWereMet(); err != nil {
		t.Fatalf("expectations: %v", err)
	}
}

// TestTwoFactorServiceRecoversEnrollmentAfterRestart: a new service instance
// recovers enabled status, secret, backup codes and the last used step.
func TestTwoFactorServiceRecoversEnrollmentAfterRestart(t *testing.T) {
	db, mock, err := sqlmock.New()
	if err != nil {
		t.Fatalf("create mock database: %v", err)
	}
	defer db.Close()

	service := NewTwoFactorService("NovaCron", []byte(testTwoFactorKey), db)
	var storedSecret, storedCodes string
	mock.ExpectQuery("SELECT secret, enabled").WithArgs("user-1").WillReturnError(sql.ErrNoRows)
	mock.ExpectExec("INSERT INTO user_two_factor").
		WithArgs("user-1", capture{&storedSecret}, false, sqlmock.AnyArg(), sqlmock.AnyArg(), capture{&storedCodes},
			"SHA1", 6, 30, int64(0)).
		WillReturnResult(sqlmock.NewResult(0, 1))
	setup, err := service.SetupTwoFactor("user-1", "user@example.com")
	if err != nil {
		t.Fatalf("setup 2FA: %v", err)
	}

	now := time.Now().UTC()
	code, _ := totp.GenerateCode(setup.Secret, now)
	mock.ExpectExec("UPDATE user_two_factor SET last_step").WithArgs("user-1", now.Unix()/30).
		WillReturnResult(sqlmock.NewResult(0, 1))
	mock.ExpectExec("INSERT INTO user_two_factor").WillReturnResult(sqlmock.NewResult(0, 1))
	if err := service.VerifyAndEnable("user-1", code); err != nil {
		t.Fatalf("enable 2FA: %v", err)
	}

	var codes []string
	_ = json.Unmarshal([]byte(storedCodes), &codes)
	mock.ExpectQuery("SELECT secret, enabled, setup_at, last_used, backup_codes").
		WithArgs("user-1").
		WillReturnRows(twoFactorRow(storedSecret, true, codes, now.Unix()/30))

	restarted := NewTwoFactorService("NovaCron", []byte(testTwoFactorKey), db)
	if !restarted.IsEnabled("user-1") {
		t.Fatal("enrollment was not restored after service restart")
	}
	if n, err := restarted.RemainingBackupCodes("user-1"); err != nil || n != BackupCodeCount {
		t.Fatalf("restored %d backup codes (err %v), want %d", n, err, BackupCodeCount)
	}
	// The step used before the restart stays used.
	if resp, _ := restarted.VerifyCode(TwoFactorVerifyRequest{UserID: "user-1", Code: code}); resp.Valid {
		t.Fatal("a code was accepted again after a restart")
	}

	next := nextStepCode(t, setup.Secret, now)
	mock.ExpectExec("UPDATE user_two_factor SET last_step").WillReturnResult(sqlmock.NewResult(0, 1))
	mock.ExpectExec("INSERT INTO user_two_factor").WillReturnResult(sqlmock.NewResult(0, 1))
	verified, err := restarted.VerifyCode(TwoFactorVerifyRequest{UserID: "user-1", Code: next})
	if err != nil || !verified.Valid {
		t.Fatalf("restored TOTP secret did not verify: %v %+v", err, verified)
	}
	if err := mock.ExpectationsWereMet(); err != nil {
		t.Fatalf("database expectations: %v", err)
	}
}

// TestTOTPCodeCannotBeReplayed (SecBackend L2): a code is accepted once; the
// same code inside its validity window is refused, as is an older step.
func TestTOTPCodeCannotBeReplayed(t *testing.T) {
	svc, setup, enabledAt := enrolledInMemory(t)
	code, _ := totp.GenerateCode(setup.Secret, enabledAt)
	if resp, _ := svc.VerifyCode(TwoFactorVerifyRequest{UserID: "user-1", Code: code}); resp.Valid {
		t.Fatal("the enabling code was accepted again")
	}
	next := nextStepCode(t, setup.Secret, enabledAt)
	if resp, _ := svc.VerifyCode(TwoFactorVerifyRequest{UserID: "user-1", Code: next}); !resp.Valid {
		t.Fatalf("a fresh code was refused: %+v", resp)
	}
	if resp, _ := svc.VerifyCode(TwoFactorVerifyRequest{UserID: "user-1", Code: next}); resp.Valid {
		t.Fatal("a code was accepted twice")
	}
	if ok, _ := svc.verifyTOTP(svc.userSecrets["user-1"], code, enabledAt); ok {
		t.Fatal("an older step was accepted after a newer one")
	}
}

// TestTwoFactorStepUpGates (SecBackend M4): with only an access token (no
// password, no current code) 2FA cannot be disabled, re-set-up or given new
// backup codes, and the stored codes are never readable again.
func TestTwoFactorStepUpGates(t *testing.T) {
	svc, setup, enabledAt := enrolledInMemory(t)
	fresh := nextStepCode(t, setup.Secret, enabledAt)

	for name, proof := range map[string]StepUp{
		"nothing":       {},
		"password only": {Password: "pw"},
		"code only":     {Code: fresh},
	} {
		if _, err := svc.DisableTwoFactor("user-1", "", proof); !errors.Is(err, ErrStepUpRequired) {
			t.Fatalf("disable with %s = %v, want ErrStepUpRequired", name, err)
		}
		if _, err := svc.RegenerateBackupCodes("user-1", proof); !errors.Is(err, ErrStepUpRequired) {
			t.Fatalf("regenerate with %s = %v, want ErrStepUpRequired", name, err)
		}
		if _, err := svc.SetupTwoFactor("user-1", "user@example.com", proof); !errors.Is(err, ErrStepUpRequired) {
			t.Fatalf("re-setup with %s = %v, want ErrStepUpRequired", name, err)
		}
	}
	if _, err := svc.DisableTwoFactor("user-1", "", StepUp{Password: "wrong", Code: fresh}); !errors.Is(err, ErrStepUpFailed) {
		t.Fatalf("disable with a wrong password = %v, want ErrStepUpFailed", err)
	}
	if _, err := svc.DisableTwoFactor("user-1", "", StepUp{Password: "pw", Code: "000000"}); !errors.Is(err, ErrStepUpFailed) {
		t.Fatalf("disable with a wrong code = %v, want ErrStepUpFailed", err)
	}
	if !svc.IsEnabled("user-1") {
		t.Fatal("2FA was disabled without step-up")
	}
	if _, err := svc.GenerateQRCode("user-1"); !errors.Is(err, ErrTwoFactorAlreadyEnabled) {
		t.Fatalf("QR of an active secret = %v, want refused", err)
	}

	// A backup code plus the password regenerates; the old codes stop working.
	codes, err := svc.RegenerateBackupCodes("user-1", StepUp{Password: "pw", Code: setup.BackupCodes[0], IsBackupCode: true})
	if err != nil || len(codes) != BackupCodeCount {
		t.Fatalf("regenerate = %d codes, %v", len(codes), err)
	}
	if n, _ := svc.RemainingBackupCodes("user-1"); n != BackupCodeCount {
		t.Fatalf("remaining after regenerate = %d", n)
	}
	if ok, _ := svc.verifyBackupCode("user-1", setup.BackupCodes[1]); ok {
		t.Fatal("an old backup code still works after regeneration")
	}

	if _, err := svc.DisableTwoFactor("user-1", "", StepUp{Password: "pw", Code: fresh}); err != nil {
		t.Fatalf("disable with step-up: %v", err)
	}
	if svc.IsEnabled("user-1") {
		t.Fatal("2FA still enabled")
	}
}

// TestTwoFactorStepUpFailsClosedWithoutPasswordSource: no database and no
// verifier means no password can be checked, so nothing is changed.
func TestTwoFactorStepUpFailsClosedWithoutPasswordSource(t *testing.T) {
	svc := NewTwoFactorService("NovaCron", []byte(testTwoFactorKey))
	setup, _ := svc.SetupTwoFactor("user-1", "user@example.com")
	now := time.Now().UTC()
	code, _ := totp.GenerateCode(setup.Secret, now)
	if err := svc.VerifyAndEnable("user-1", code); err != nil {
		t.Fatalf("enable: %v", err)
	}
	if _, err := svc.DisableTwoFactor("user-1", "", StepUp{Password: "pw", Code: nextStepCode(t, setup.Secret, now)}); err == nil {
		t.Fatal("disabled without any way to check the password")
	}
}

// TestDisableTwoFactorRevokesOtherSessions: disabling commits the 2FA row and
// the revocation of every other session in one transaction.
func TestDisableTwoFactorRevokesOtherSessions(t *testing.T) {
	db, mock, err := sqlmock.New()
	if err != nil {
		t.Fatalf("sqlmock: %v", err)
	}
	defer db.Close()
	svc := NewTwoFactorService("NovaCron", []byte(testTwoFactorKey), db)
	secret := "JBSWY3DPEHPK3PXPJBSWY3DPEHPK3PXP"
	sealed, _ := svc.encryptSecret("user-1", secret)
	mock.ExpectQuery("SELECT secret, enabled").WithArgs("user-1").
		WillReturnRows(twoFactorRow(sealed, true, []string{}, 0))
	hash, _ := bcrypt.GenerateFromPassword([]byte("pw"), bcrypt.MinCost)
	mock.ExpectQuery("SELECT password_hash FROM users").WithArgs("user-1").
		WillReturnRows(sqlmock.NewRows([]string{"password_hash"}).AddRow(string(hash)))
	mock.ExpectExec("UPDATE user_two_factor SET last_step").WillReturnResult(sqlmock.NewResult(0, 1))
	mock.ExpectBegin()
	mock.ExpectExec("INSERT INTO user_two_factor").
		WithArgs("user-1", sqlmock.AnyArg(), false, sqlmock.AnyArg(), sqlmock.AnyArg(), "[]", "SHA1", 6, 30, sqlmock.AnyArg()).
		WillReturnResult(sqlmock.NewResult(0, 1))
	mock.ExpectExec("UPDATE sessions SET revoked_at").WithArgs("user-1", "sess-keep").
		WillReturnResult(sqlmock.NewResult(0, 3))
	mock.ExpectCommit()

	code, _ := totp.GenerateCode(secret, time.Now().UTC())
	revoked, err := svc.DisableTwoFactor("user-1", "sess-keep", StepUp{Password: "pw", Code: code})
	if err != nil || revoked != 3 {
		t.Fatalf("disable = %d %v, want 3 sessions revoked", revoked, err)
	}
	if err := mock.ExpectationsWereMet(); err != nil {
		t.Fatalf("expectations: %v", err)
	}
}

// TestTwoFactorDBReplayAcrossInstances: against a real database, a code one
// service instance accepted is refused by another (the step is claimed in
// the row, not only in memory), and disabling revokes the other sessions.
func TestTwoFactorDBReplayAcrossInstances(t *testing.T) {
	db := getTestDB(t)
	if db == nil {
		return
	}
	defer db.Close()
	manager := NewSimpleAuthManager("test-secret", db)
	username := "twofa_" + time.Now().Format("20060102150405.000000000")
	user, err := manager.CreateUser(username, authGeneratedEmail(), "ValidPassword123!", "viewer", "")
	if err != nil {
		t.Fatalf("create user: %v", err)
	}
	defer db.Exec(`DELETE FROM users WHERE id = $1`, user.ID)

	a := NewTwoFactorService("NovaCron", []byte(testTwoFactorKey), db)
	setup, err := a.SetupTwoFactor(user.ID, username)
	if err != nil {
		t.Fatalf("setup: %v", err)
	}
	var stored string
	if err := db.QueryRow(`SELECT secret FROM user_two_factor WHERE user_id = $1`, user.ID).Scan(&stored); err != nil ||
		!strings.HasPrefix(stored, "enc:v1:") || strings.Contains(stored, setup.Secret) {
		t.Fatalf("stored secret %q (err %v) is not sealed", stored, err)
	}
	now := time.Now().UTC()
	code, _ := totp.GenerateCode(setup.Secret, now)
	if err := a.VerifyAndEnable(user.ID, code); err != nil {
		t.Fatalf("enable: %v", err)
	}
	b := NewTwoFactorService("NovaCron", []byte(testTwoFactorKey), db)
	if resp, _ := b.VerifyCode(TwoFactorVerifyRequest{UserID: user.ID, Code: code}); resp.Valid {
		t.Fatal("a second instance accepted a code already used")
	}

	var keep, other string
	for _, id := range []*string{&keep, &other} {
		if err := db.QueryRow(`INSERT INTO sessions (user_id, refresh_token_hash, expires_at) VALUES ($1, $2, NOW() + interval '1 day') RETURNING id::text`,
			user.ID, "h-"+time.Now().Format("150405.000000000")).Scan(id); err != nil {
			t.Fatalf("seed session: %v", err)
		}
	}
	if _, err := b.DisableTwoFactor(user.ID, keep, StepUp{Password: "wrong", Code: nextStepCode(t, setup.Secret, now)}); !errors.Is(err, ErrStepUpFailed) {
		t.Fatalf("disable with a wrong password = %v", err)
	}
	revoked, err := b.DisableTwoFactor(user.ID, keep, StepUp{Password: "ValidPassword123!", Code: nextStepCode(t, setup.Secret, now)})
	if err != nil || revoked != 1 {
		t.Fatalf("disable = %d %v, want 1 other session revoked", revoked, err)
	}
	var keepRevoked, otherRevoked sql.NullTime
	_ = db.QueryRow(`SELECT revoked_at FROM sessions WHERE id = $1`, keep).Scan(&keepRevoked)
	_ = db.QueryRow(`SELECT revoked_at FROM sessions WHERE id = $1`, other).Scan(&otherRevoked)
	if keepRevoked.Valid || !otherRevoked.Valid {
		t.Fatalf("sessions after disable: keep revoked=%v other revoked=%v, want only the other", keepRevoked.Valid, otherRevoked.Valid)
	}
}
