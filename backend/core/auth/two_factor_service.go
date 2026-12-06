package auth

import (
	"crypto/aes"
	"crypto/cipher"
	"crypto/hmac"
	"crypto/rand"
	"crypto/sha256"
	"crypto/subtle"
	"database/sql"
	"encoding/base64"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"log"
	"strings"
	"sync"
	"time"

	"github.com/pquerna/otp"
	"github.com/pquerna/otp/totp"
	"github.com/skip2/go-qrcode"
	"golang.org/x/crypto/bcrypt"
)

// TwoFactorService manages 2FA operations.
//
// At rest a TOTP secret is AES-256-GCM encrypted under a key derived from
// encryptionKey ("enc:v1:" prefix) and every backup code is stored only as an
// HMAC-SHA256 digest ("h1:" prefix); rows written by earlier releases in
// plaintext are converted the first time they are read. Each user's last
// accepted TOTP time step is recorded, so a code is accepted at most once.
type TwoFactorService struct {
	mu            sync.RWMutex
	userSecrets   map[string]*UserTwoFactor
	rateLimiter   map[string]*RateLimit
	issuer        string
	encryptionKey []byte
	db            *sql.DB
	// passwordVerifier checks a user's password for step-up confirmation.
	// With a database it defaults to bcrypt against users.password_hash.
	passwordVerifier func(userID, password string) error
}

// UserTwoFactor stores 2FA data for a user. In memory Secret is the plain
// TOTP secret and BackupCodes holds digests only.
type UserTwoFactor struct {
	UserID      string    `json:"user_id"`
	Secret      string    `json:"secret"`
	Enabled     bool      `json:"enabled"`
	SetupAt     time.Time `json:"setup_at"`
	LastUsed    time.Time `json:"last_used"`
	BackupCodes []string  `json:"backup_codes"`
	Algorithm   string    `json:"algorithm"`
	Digits      int       `json:"digits"`
	Period      int       `json:"period"`
	// LastStep is the last accepted TOTP time step (unix time / period).
	LastStep int64 `json:"-"`
}

// RateLimit tracks verification attempts
type RateLimit struct {
	Attempts     int       `json:"attempts"`
	LastReset    time.Time `json:"last_reset"`
	Blocked      bool      `json:"blocked"`
	BlockedUntil time.Time `json:"blocked_until"`
}

// TwoFactorSetupResponse contains setup information. BackupCodes are the
// only time the plain codes leave the service.
type TwoFactorSetupResponse struct {
	Secret      string   `json:"secret"`
	QRCodeURL   string   `json:"qr_code_url"`
	BackupCodes []string `json:"backup_codes"`
	Manual      string   `json:"manual_entry_key"`
}

// TwoFactorVerifyRequest represents a verification request
type TwoFactorVerifyRequest struct {
	UserID       string `json:"user_id"`
	Code         string `json:"code"`
	IsBackupCode bool   `json:"is_backup_code,omitempty"`
}

// TwoFactorVerifyResponse represents a verification response
type TwoFactorVerifyResponse struct {
	Valid          bool   `json:"valid"`
	RemainingCodes int    `json:"remaining_backup_codes,omitempty"`
	Error          string `json:"error,omitempty"`
}

// StepUp is the proof a sensitive 2FA change needs on top of the access
// token: the account password and, when 2FA is enabled, a current TOTP code
// or an unused backup code.
type StepUp struct {
	Password     string `json:"password"`
	Code         string `json:"code"`
	IsBackupCode bool   `json:"is_backup_code,omitempty"`
}

var (
	// ErrStepUpRequired means the password or the second-factor code is missing.
	ErrStepUpRequired = errors.New("password and a current 2FA code are required")
	// ErrStepUpFailed means the password or the code is wrong (or replayed).
	ErrStepUpFailed = errors.New("invalid password or 2FA code")
	// ErrTwoFactorRateLimited means too many failed attempts.
	ErrTwoFactorRateLimited = errors.New("too many failed 2FA attempts")
	// ErrTwoFactorNotEnabled means the operation needs an enabled 2FA.
	ErrTwoFactorNotEnabled = errors.New("2FA not enabled for user")
	// ErrTwoFactorAlreadyEnabled means the operation is only valid during setup.
	ErrTwoFactorAlreadyEnabled = errors.New("2FA already enabled for user")
)

const (
	MaxVerificationAttempts = 5
	RateLimitWindow         = 15 * time.Minute
	BlockDuration           = 30 * time.Minute
	BackupCodeLength        = 8
	BackupCodeCount         = 10

	encryptedSecretPrefix = "enc:v1:"
	hashedBackupPrefix    = "h1:"
)

// NewTwoFactorService creates a new 2FA service. An optional database enables
// persistence; without one, state remains in memory.
func NewTwoFactorService(issuer string, encryptionKey []byte, db ...*sql.DB) *TwoFactorService {
	service := &TwoFactorService{
		userSecrets:   make(map[string]*UserTwoFactor),
		rateLimiter:   make(map[string]*RateLimit),
		issuer:        issuer,
		encryptionKey: append([]byte(nil), encryptionKey...),
	}
	if len(db) > 0 && db[0] != nil {
		service.db = db[0]
		service.passwordVerifier = service.verifyPasswordFromDB
	}
	return service
}

// SetPasswordVerifier replaces how step-up confirmation checks a password.
func (tfs *TwoFactorService) SetPasswordVerifier(verify func(userID, password string) error) {
	tfs.mu.Lock()
	defer tfs.mu.Unlock()
	tfs.passwordVerifier = verify
}

// verifyPasswordFromDB checks password against the user's bcrypt hash.
func (tfs *TwoFactorService) verifyPasswordFromDB(userID, password string) error {
	var hash string
	if err := tfs.db.QueryRow(`SELECT password_hash FROM users WHERE id = $1`, userID).Scan(&hash); err != nil {
		if errors.Is(err, sql.ErrNoRows) {
			return ErrStepUpFailed
		}
		return fmt.Errorf("load password hash: %w", err)
	}
	if bcrypt.CompareHashAndPassword([]byte(hash), []byte(password)) != nil {
		return ErrStepUpFailed
	}
	return nil
}

// derivedKey derives a purpose-bound 32-byte key from the configured key.
func (tfs *TwoFactorService) derivedKey(purpose string) ([]byte, error) {
	if len(tfs.encryptionKey) == 0 {
		return nil, errors.New("2FA encryption key not configured")
	}
	mac := hmac.New(sha256.New, tfs.encryptionKey)
	mac.Write([]byte("novacron-2fa:" + purpose))
	return mac.Sum(nil), nil
}

func (tfs *TwoFactorService) secretAEAD() (cipher.AEAD, error) {
	key, err := tfs.derivedKey("totp-secret")
	if err != nil {
		return nil, err
	}
	block, err := aes.NewCipher(key)
	if err != nil {
		return nil, err
	}
	return cipher.NewGCM(block)
}

// encryptSecret seals a TOTP secret for storage, bound to its user id.
func (tfs *TwoFactorService) encryptSecret(userID, secret string) (string, error) {
	aead, err := tfs.secretAEAD()
	if err != nil {
		return "", err
	}
	nonce := make([]byte, aead.NonceSize())
	if _, err := rand.Read(nonce); err != nil {
		return "", err
	}
	sealed := aead.Seal(nonce, nonce, []byte(secret), []byte(userID))
	return encryptedSecretPrefix + base64.RawStdEncoding.EncodeToString(sealed), nil
}

// decryptSecret opens a stored secret. legacy reports a plaintext row from
// before encryption, which the caller re-saves encrypted.
func (tfs *TwoFactorService) decryptSecret(userID, stored string) (secret string, legacy bool, err error) {
	if !strings.HasPrefix(stored, encryptedSecretPrefix) {
		return stored, true, nil
	}
	aead, err := tfs.secretAEAD()
	if err != nil {
		return "", false, err
	}
	raw, err := base64.RawStdEncoding.DecodeString(strings.TrimPrefix(stored, encryptedSecretPrefix))
	if err != nil || len(raw) < aead.NonceSize() {
		return "", false, errors.New("stored 2FA secret is malformed")
	}
	plain, err := aead.Open(nil, raw[:aead.NonceSize()], raw[aead.NonceSize():], []byte(userID))
	if err != nil {
		return "", false, errors.New("stored 2FA secret does not decrypt with the configured key")
	}
	return string(plain), false, nil
}

// hashBackupCode returns the stored digest of a backup code.
func (tfs *TwoFactorService) hashBackupCode(code string) (string, error) {
	key, err := tfs.derivedKey("backup-code")
	if err != nil {
		return "", err
	}
	mac := hmac.New(sha256.New, key)
	mac.Write([]byte(strings.ToUpper(strings.TrimSpace(code))))
	return hashedBackupPrefix + hex.EncodeToString(mac.Sum(nil)), nil
}

func (tfs *TwoFactorService) hashBackupCodes(codes []string) ([]string, error) {
	out := make([]string, 0, len(codes))
	for _, c := range codes {
		h, err := tfs.hashBackupCode(c)
		if err != nil {
			return nil, err
		}
		out = append(out, h)
	}
	return out, nil
}

// loadUser retrieves 2FA state lazily so new service instances recover
// enrollment state without eagerly scanning every user at startup. A row
// still holding a plaintext secret or plaintext backup codes is converted
// and written back.
func (tfs *TwoFactorService) loadUser(userID string) (*UserTwoFactor, error) {
	tfs.mu.RLock()
	user, exists := tfs.userSecrets[userID]
	tfs.mu.RUnlock()
	if exists {
		return user, nil
	}
	if tfs.db == nil {
		return nil, sql.ErrNoRows
	}

	var backupCodesJSON []byte
	var storedSecret string
	user = &UserTwoFactor{UserID: userID}
	err := tfs.db.QueryRow(`
		SELECT secret, enabled, setup_at, last_used, backup_codes,
		       algorithm, digits, period, last_step
		FROM user_two_factor WHERE user_id = $1
	`, userID).Scan(
		&storedSecret, &user.Enabled, &user.SetupAt, &user.LastUsed,
		&backupCodesJSON, &user.Algorithm, &user.Digits, &user.Period, &user.LastStep,
	)
	if err != nil {
		return nil, err
	}
	secret, legacySecret, err := tfs.decryptSecret(userID, storedSecret)
	if err != nil {
		return nil, err
	}
	user.Secret = secret
	var codes []string
	if err := json.Unmarshal(backupCodesJSON, &codes); err != nil {
		return nil, fmt.Errorf("decode stored 2FA backup codes: %w", err)
	}
	legacyCodes := false
	for i, c := range codes {
		if !strings.HasPrefix(c, hashedBackupPrefix) {
			h, err := tfs.hashBackupCode(c)
			if err != nil {
				return nil, err
			}
			codes[i] = h
			legacyCodes = true
		}
	}
	user.BackupCodes = codes

	tfs.mu.Lock()
	if cached, found := tfs.userSecrets[userID]; found {
		user = cached
	} else {
		tfs.userSecrets[userID] = user
		if legacySecret || legacyCodes {
			if err := tfs.saveUser(user); err != nil {
				log.Printf("2FA: converting stored plaintext secrets for user %s failed: %v", userID, err)
			}
		}
	}
	tfs.mu.Unlock()
	return user, nil
}

// saveUser persists a user's 2FA state with the secret encrypted. last_step
// only moves forward, so a stale in-memory copy cannot re-open a used step.
func (tfs *TwoFactorService) saveUser(user *UserTwoFactor) error {
	if tfs.db == nil {
		return nil
	}
	secret, err := tfs.encryptSecret(user.UserID, user.Secret)
	if err != nil {
		return fmt.Errorf("encrypt 2FA secret: %w", err)
	}
	codes := user.BackupCodes
	if codes == nil {
		codes = []string{}
	}
	backupCodes, err := json.Marshal(codes)
	if err != nil {
		return fmt.Errorf("encode 2FA backup codes: %w", err)
	}
	_, err = tfs.db.Exec(sqlSaveTwoFactor, user.UserID, secret, user.Enabled, user.SetupAt, user.LastUsed,
		string(backupCodes), user.Algorithm, user.Digits, user.Period, user.LastStep)
	if err != nil {
		return fmt.Errorf("persist 2FA state: %w", err)
	}
	return nil
}

const (
	sqlSaveTwoFactor = `
		INSERT INTO user_two_factor
			(user_id, secret, enabled, setup_at, last_used, backup_codes, algorithm, digits, period, last_step)
		VALUES ($1, $2, $3, $4, $5, $6::jsonb, $7, $8, $9, $10)
		ON CONFLICT (user_id) DO UPDATE SET
			secret = EXCLUDED.secret, enabled = EXCLUDED.enabled,
			setup_at = EXCLUDED.setup_at, last_used = EXCLUDED.last_used,
			backup_codes = EXCLUDED.backup_codes, algorithm = EXCLUDED.algorithm,
			digits = EXCLUDED.digits, period = EXCLUDED.period,
			last_step = GREATEST(user_two_factor.last_step, EXCLUDED.last_step)`
	// sqlClaimTOTPStep records an accepted time step only if it is newer
	// than every step accepted before, atomically across processes.
	sqlClaimTOTPStep = `
		UPDATE user_two_factor SET last_step = $2, last_used = NOW()
		WHERE user_id = $1 AND last_step < $2`
	// sqlRevokeOtherSessions ends every live session of the user except the
	// one making the request.
	sqlRevokeOtherSessions = `
		UPDATE sessions SET revoked_at = NOW()
		WHERE user_id = $1 AND revoked_at IS NULL AND id::text <> $2`
)

// SetupTwoFactor initiates 2FA setup for a user. Replacing a secret that is
// already enabled needs step-up confirmation with the current factor.
func (tfs *TwoFactorService) SetupTwoFactor(userID, accountName string, proof ...StepUp) (*TwoFactorSetupResponse, error) {
	if userID == "" || accountName == "" {
		return nil, fmt.Errorf("user ID and account name are required")
	}
	if existing, err := tfs.loadUser(userID); err == nil && tfs.enabled(existing) {
		var p StepUp
		if len(proof) > 0 {
			p = proof[0]
		}
		if err := tfs.ConfirmStepUp(userID, p); err != nil {
			return nil, err
		}
	} else if err != nil && !errors.Is(err, sql.ErrNoRows) {
		return nil, fmt.Errorf("failed to load 2FA state: %w", err)
	}

	// Generate secret
	key, err := totp.Generate(totp.GenerateOpts{
		Issuer:      tfs.issuer,
		AccountName: accountName,
		SecretSize:  32,
		Digits:      otp.DigitsSix,
		Algorithm:   otp.AlgorithmSHA1,
		Period:      30,
	})
	if err != nil {
		return nil, fmt.Errorf("failed to generate TOTP key: %w", err)
	}

	// Generate backup codes; only their digests are kept.
	backupCodes, err := tfs.generateBackupCodes()
	if err != nil {
		return nil, fmt.Errorf("failed to generate backup codes: %w", err)
	}
	hashed, err := tfs.hashBackupCodes(backupCodes)
	if err != nil {
		return nil, err
	}

	// Store user 2FA data (not enabled yet).
	userTwoFactor := &UserTwoFactor{
		UserID:      userID,
		Secret:      key.Secret(),
		Enabled:     false,
		SetupAt:     time.Now(),
		BackupCodes: hashed,
		Algorithm:   otp.AlgorithmSHA1.String(),
		Digits:      int(otp.DigitsSix),
		Period:      30,
	}
	tfs.mu.Lock()
	if prev, ok := tfs.userSecrets[userID]; ok {
		userTwoFactor.LastStep = prev.LastStep
	}
	err = tfs.saveUser(userTwoFactor)
	if err == nil {
		tfs.userSecrets[userID] = userTwoFactor
	}
	tfs.mu.Unlock()
	if err != nil {
		return nil, err
	}

	// Generate manual entry key (formatted for user convenience)
	manualKey := tfs.formatManualEntryKey(key.Secret())

	response := &TwoFactorSetupResponse{
		Secret:      key.Secret(),
		QRCodeURL:   key.URL(),
		BackupCodes: backupCodes,
		Manual:      manualKey,
	}

	log.Printf("2FA setup initiated for user: %s", userID)
	return response, nil
}

func (tfs *TwoFactorService) enabled(user *UserTwoFactor) bool {
	tfs.mu.RLock()
	defer tfs.mu.RUnlock()
	return user.Enabled
}

// ConfirmStepUp checks the password and, when 2FA is enabled, a current TOTP
// code (not replayed) or an unused backup code (consumed). Failures count
// against the same rate limit as verification.
func (tfs *TwoFactorService) ConfirmStepUp(userID string, p StepUp) error {
	user, err := tfs.loadUser(userID)
	notSetUp := errors.Is(err, sql.ErrNoRows)
	if err != nil && !notSetUp {
		return fmt.Errorf("failed to load 2FA state: %w", err)
	}
	needCode := !notSetUp && tfs.enabled(user)
	if p.Password == "" || (needCode && strings.TrimSpace(p.Code) == "") {
		return ErrStepUpRequired
	}
	if err := tfs.checkRateLimit(userID); err != nil {
		return ErrTwoFactorRateLimited
	}
	tfs.mu.RLock()
	verify := tfs.passwordVerifier
	tfs.mu.RUnlock()
	if verify == nil {
		return errors.New("password verification unavailable")
	}
	if err := verify(userID, p.Password); err != nil {
		if errors.Is(err, ErrStepUpFailed) {
			tfs.recordFailedAttempt(userID)
			return ErrStepUpFailed
		}
		return err
	}
	if needCode {
		ok, err := tfs.verifyCode(userID, strings.TrimSpace(p.Code), p.IsBackupCode)
		if err != nil {
			return err
		}
		if !ok {
			tfs.recordFailedAttempt(userID)
			return ErrStepUpFailed
		}
	}
	tfs.resetRateLimit(userID)
	return nil
}

// GenerateQRCode generates a QR code image for the setup
func (tfs *TwoFactorService) GenerateQRCode(userID string) ([]byte, error) {
	userTwoFactor, err := tfs.loadUser(userID)
	if err != nil {
		return nil, fmt.Errorf("2FA not set up for user %s", userID)
	}
	// The QR code carries the secret: it is shown while enrolling only, so a
	// stolen access token cannot read an active secret back out.
	if tfs.enabled(userTwoFactor) {
		return nil, ErrTwoFactorAlreadyEnabled
	}

	// Reconstruct the URL for QR code generation
	key, err := otp.NewKeyFromURL(fmt.Sprintf(
		"otpauth://totp/%s:%s?secret=%s&issuer=%s&algorithm=SHA1&digits=6&period=30",
		tfs.issuer, userID, userTwoFactor.Secret, tfs.issuer,
	))
	if err != nil {
		return nil, fmt.Errorf("failed to create OTP key: %w", err)
	}

	// Generate QR code
	qrCode, err := qrcode.Encode(key.URL(), qrcode.Medium, 256)
	if err != nil {
		return nil, fmt.Errorf("failed to generate QR code: %w", err)
	}

	return qrCode, nil
}

// VerifyAndEnable verifies a code and enables 2FA if successful
func (tfs *TwoFactorService) VerifyAndEnable(userID, code string) error {
	if err := tfs.checkRateLimit(userID); err != nil {
		return err
	}

	valid, err := tfs.verifyCode(userID, code, false)
	if err != nil {
		tfs.recordFailedAttempt(userID)
		return err
	}

	if !valid {
		tfs.recordFailedAttempt(userID)
		return fmt.Errorf("invalid verification code")
	}

	// Enable 2FA
	tfs.mu.Lock()
	userTwoFactor := tfs.userSecrets[userID]
	userTwoFactor.Enabled = true
	userTwoFactor.LastUsed = time.Now()
	err = tfs.saveUser(userTwoFactor)
	tfs.mu.Unlock()
	if err != nil {
		return err
	}

	// Reset rate limiting on successful enable
	tfs.resetRateLimit(userID)

	log.Printf("2FA enabled for user: %s", userID)
	return nil
}

// VerifyCode verifies a 2FA code for authentication
func (tfs *TwoFactorService) VerifyCode(req TwoFactorVerifyRequest) (*TwoFactorVerifyResponse, error) {
	if err := tfs.checkRateLimit(req.UserID); err != nil {
		return &TwoFactorVerifyResponse{
			Valid: false,
			Error: err.Error(),
		}, nil
	}

	valid, err := tfs.verifyCode(req.UserID, req.Code, req.IsBackupCode)
	if err != nil {
		tfs.recordFailedAttempt(req.UserID)
		return &TwoFactorVerifyResponse{
			Valid: false,
			Error: err.Error(),
		}, nil
	}

	if !valid {
		tfs.recordFailedAttempt(req.UserID)
		return &TwoFactorVerifyResponse{
			Valid: false,
			Error: "Invalid code",
		}, nil
	}

	// Successful verification - reset rate limit
	tfs.resetRateLimit(req.UserID)

	// Update last used timestamp
	tfs.mu.Lock()
	if userTwoFactor, exists := tfs.userSecrets[req.UserID]; exists {
		userTwoFactor.LastUsed = time.Now()
		err = tfs.saveUser(userTwoFactor)
	}
	tfs.mu.Unlock()
	if err != nil {
		return nil, err
	}

	// Get remaining backup codes count
	remainingCodes := tfs.getRemainingBackupCodesCount(req.UserID)

	return &TwoFactorVerifyResponse{
		Valid:          true,
		RemainingCodes: remainingCodes,
	}, nil
}

// verifyCode checks a TOTP code (at most once per time step) or consumes a
// backup code.
func (tfs *TwoFactorService) verifyCode(userID, code string, isBackupCode bool) (bool, error) {
	userTwoFactor, err := tfs.loadUser(userID)
	if err != nil {
		if errors.Is(err, sql.ErrNoRows) {
			return false, fmt.Errorf("2FA not set up for user: %w", err)
		}
		return false, fmt.Errorf("failed to load 2FA state: %w", err)
	}
	if isBackupCode {
		if !tfs.enabled(userTwoFactor) {
			return false, ErrTwoFactorNotEnabled
		}
		return tfs.verifyBackupCode(userID, code)
	}
	return tfs.verifyTOTP(userTwoFactor, code, time.Now().UTC())
}

// verifyTOTP accepts code when it matches a time step within one period of
// now that is newer than every step accepted before, and records that step.
func (tfs *TwoFactorService) verifyTOTP(user *UserTwoFactor, code string, now time.Time) (bool, error) {
	tfs.mu.Lock()
	defer tfs.mu.Unlock()
	period := int64(user.Period)
	if period <= 0 {
		period = 30
	}
	opts := totp.ValidateOpts{Period: uint(period), Digits: otp.Digits(user.Digits), Algorithm: otp.AlgorithmSHA1}
	if opts.Digits == 0 {
		opts.Digits = otp.DigitsSix
	}
	current := now.Unix() / period
	matched := int64(-1)
	for step := current - 1; step <= current+1; step++ {
		want, err := totp.GenerateCodeCustom(user.Secret, time.Unix(step*period, 0).UTC(), opts)
		if err != nil {
			return false, fmt.Errorf("TOTP validation failed: %w", err)
		}
		if subtle.ConstantTimeCompare([]byte(want), []byte(code)) == 1 {
			matched = step
		}
	}
	if matched < 0 || matched <= user.LastStep {
		return false, nil
	}
	if tfs.db != nil {
		res, err := tfs.db.Exec(sqlClaimTOTPStep, user.UserID, matched)
		if err != nil {
			return false, fmt.Errorf("record 2FA time step: %w", err)
		}
		if n, _ := res.RowsAffected(); n == 0 {
			// Another process accepted this step (or a later one) first.
			return false, nil
		}
	}
	user.LastStep = matched
	user.LastUsed = now
	return true, nil
}

// verifyBackupCode verifies and consumes a backup code
func (tfs *TwoFactorService) verifyBackupCode(userID, code string) (bool, error) {
	digest, err := tfs.hashBackupCode(code)
	if err != nil {
		return false, err
	}
	tfs.mu.Lock()
	defer tfs.mu.Unlock()

	userTwoFactor, exists := tfs.userSecrets[userID]
	if !exists {
		return false, fmt.Errorf("2FA not set up for user")
	}

	for i, stored := range userTwoFactor.BackupCodes {
		if subtle.ConstantTimeCompare([]byte(digest), []byte(stored)) == 1 {
			previousCodes := append([]string(nil), userTwoFactor.BackupCodes...)
			userTwoFactor.BackupCodes = append(
				append([]string(nil), userTwoFactor.BackupCodes[:i]...),
				userTwoFactor.BackupCodes[i+1:]...,
			)
			if err := tfs.saveUser(userTwoFactor); err != nil {
				userTwoFactor.BackupCodes = previousCodes
				return false, err
			}
			log.Printf("Backup code used for user: %s, remaining: %d", userID, len(userTwoFactor.BackupCodes))
			return true, nil
		}
	}

	return false, nil
}

// RegenerateBackupCodes replaces a user's backup codes after step-up
// confirmation and returns the new codes, the only time they are readable.
func (tfs *TwoFactorService) RegenerateBackupCodes(userID string, proof StepUp) ([]string, error) {
	userTwoFactor, err := tfs.loadUser(userID)
	if err != nil {
		return nil, fmt.Errorf("2FA not set up for user: %w", err)
	}
	if !tfs.enabled(userTwoFactor) {
		return nil, ErrTwoFactorNotEnabled
	}
	if err := tfs.ConfirmStepUp(userID, proof); err != nil {
		return nil, err
	}

	backupCodes, err := tfs.generateBackupCodes()
	if err != nil {
		return nil, fmt.Errorf("failed to generate backup codes: %w", err)
	}
	hashed, err := tfs.hashBackupCodes(backupCodes)
	if err != nil {
		return nil, err
	}
	tfs.mu.Lock()
	defer tfs.mu.Unlock()
	previousCodes := userTwoFactor.BackupCodes
	userTwoFactor.BackupCodes = hashed
	if err := tfs.saveUser(userTwoFactor); err != nil {
		userTwoFactor.BackupCodes = previousCodes
		return nil, err
	}
	log.Printf("Backup codes regenerated for user: %s", userID)
	return backupCodes, nil
}

// RemainingBackupCodes reports how many unused backup codes a user has. The
// codes themselves are stored as digests and cannot be read back.
func (tfs *TwoFactorService) RemainingBackupCodes(userID string) (int, error) {
	userTwoFactor, err := tfs.loadUser(userID)
	if err != nil {
		return 0, fmt.Errorf("2FA not set up for user: %w", err)
	}
	tfs.mu.RLock()
	defer tfs.mu.RUnlock()
	if !userTwoFactor.Enabled {
		return 0, ErrTwoFactorNotEnabled
	}
	return len(userTwoFactor.BackupCodes), nil
}

// DisableTwoFactor turns 2FA off after step-up confirmation and revokes
// every other live session of the user (keepSessionID is the caller's own),
// so a session opened with the factor does not outlive it. It returns how
// many sessions were revoked.
func (tfs *TwoFactorService) DisableTwoFactor(userID, keepSessionID string, proof StepUp) (int64, error) {
	userTwoFactor, err := tfs.loadUser(userID)
	if err != nil {
		return 0, fmt.Errorf("2FA not set up for user: %w", err)
	}
	if err := tfs.ConfirmStepUp(userID, proof); err != nil {
		return 0, err
	}
	tfs.mu.Lock()
	defer tfs.mu.Unlock()

	wasEnabled := userTwoFactor.Enabled
	previousCodes := userTwoFactor.BackupCodes
	userTwoFactor.Enabled = false
	userTwoFactor.BackupCodes = nil
	restore := func() {
		userTwoFactor.Enabled = wasEnabled
		userTwoFactor.BackupCodes = previousCodes
	}
	if tfs.db == nil {
		delete(tfs.rateLimiter, userID)
		log.Printf("2FA disabled for user: %s", userID)
		return 0, nil
	}
	secret, err := tfs.encryptSecret(userID, userTwoFactor.Secret)
	if err != nil {
		restore()
		return 0, err
	}
	tx, err := tfs.db.Begin()
	if err != nil {
		restore()
		return 0, err
	}
	defer func() { _ = tx.Rollback() }()
	if _, err := tx.Exec(sqlSaveTwoFactor, userID, secret, false, userTwoFactor.SetupAt, userTwoFactor.LastUsed,
		"[]", userTwoFactor.Algorithm, userTwoFactor.Digits, userTwoFactor.Period, userTwoFactor.LastStep); err != nil {
		restore()
		return 0, fmt.Errorf("persist 2FA state: %w", err)
	}
	res, err := tx.Exec(sqlRevokeOtherSessions, userID, keepSessionID)
	if err != nil {
		restore()
		return 0, fmt.Errorf("revoke other sessions: %w", err)
	}
	if err := tx.Commit(); err != nil {
		restore()
		return 0, err
	}
	revoked, _ := res.RowsAffected()
	delete(tfs.rateLimiter, userID)
	log.Printf("2FA disabled for user: %s (revoked %d other sessions)", userID, revoked)
	return revoked, nil
}

// IsEnabled checks if 2FA is enabled for a user
func (tfs *TwoFactorService) IsEnabled(userID string) bool {
	userTwoFactor, err := tfs.loadUser(userID)
	if err != nil {
		return false
	}
	tfs.mu.RLock()
	defer tfs.mu.RUnlock()
	return userTwoFactor.Enabled
}

// GetUserTwoFactorInfo returns 2FA information for a user (without secrets)
func (tfs *TwoFactorService) GetUserTwoFactorInfo(userID string) (*UserTwoFactor, error) {
	userTwoFactor, err := tfs.loadUser(userID)
	if err != nil {
		return nil, fmt.Errorf("2FA not set up for user: %w", err)
	}
	tfs.mu.RLock()
	defer tfs.mu.RUnlock()

	// Return sanitized copy without secrets
	info := &UserTwoFactor{
		UserID:    userTwoFactor.UserID,
		Enabled:   userTwoFactor.Enabled,
		SetupAt:   userTwoFactor.SetupAt,
		LastUsed:  userTwoFactor.LastUsed,
		Algorithm: userTwoFactor.Algorithm,
		Digits:    userTwoFactor.Digits,
		Period:    userTwoFactor.Period,
	}

	return info, nil
}

// generateBackupCodes generates secure backup codes
func (tfs *TwoFactorService) generateBackupCodes() ([]string, error) {
	codes := make([]string, BackupCodeCount)

	for i := 0; i < BackupCodeCount; i++ {
		code, err := tfs.generateSecureCode(BackupCodeLength)
		if err != nil {
			return nil, err
		}
		codes[i] = code
	}

	return codes, nil
}

// generateSecureCode generates a secure random code
func (tfs *TwoFactorService) generateSecureCode(length int) (string, error) {
	bytes := make([]byte, length)
	if _, err := rand.Read(bytes); err != nil {
		return "", err
	}

	// Use base32 encoding for better human readability
	code := base64.StdEncoding.EncodeToString(bytes)
	// Remove padding and take only the required length
	code = strings.TrimRight(code, "=")
	if len(code) > length {
		code = code[:length]
	}

	return strings.ToUpper(code), nil
}

// formatManualEntryKey formats the secret for manual entry
func (tfs *TwoFactorService) formatManualEntryKey(secret string) string {
	// Format as groups of 4 characters for better readability
	var formatted strings.Builder
	for i, char := range secret {
		if i > 0 && i%4 == 0 {
			formatted.WriteString(" ")
		}
		formatted.WriteRune(char)
	}
	return formatted.String()
}

// checkRateLimit checks if a user is rate limited
func (tfs *TwoFactorService) checkRateLimit(userID string) error {
	tfs.mu.Lock()
	defer tfs.mu.Unlock()

	limit, exists := tfs.rateLimiter[userID]
	if !exists {
		tfs.rateLimiter[userID] = &RateLimit{
			Attempts:  0,
			LastReset: time.Now(),
		}
		return nil
	}

	now := time.Now()

	// Check if user is currently blocked
	if limit.Blocked && now.Before(limit.BlockedUntil) {
		return fmt.Errorf("too many failed attempts, blocked until %v", limit.BlockedUntil.Format(time.RFC3339))
	}

	// Reset block if time has passed
	if limit.Blocked && now.After(limit.BlockedUntil) {
		limit.Blocked = false
		limit.Attempts = 0
		limit.LastReset = now
	}

	// Reset attempts if window has passed
	if now.Sub(limit.LastReset) > RateLimitWindow {
		limit.Attempts = 0
		limit.LastReset = now
	}

	return nil
}

// recordFailedAttempt records a failed verification attempt
func (tfs *TwoFactorService) recordFailedAttempt(userID string) {
	tfs.mu.Lock()
	defer tfs.mu.Unlock()

	limit, exists := tfs.rateLimiter[userID]
	if !exists {
		limit = &RateLimit{
			Attempts:  0,
			LastReset: time.Now(),
		}
		tfs.rateLimiter[userID] = limit
	}

	limit.Attempts++

	if limit.Attempts >= MaxVerificationAttempts {
		limit.Blocked = true
		limit.BlockedUntil = time.Now().Add(BlockDuration)
		log.Printf("User %s blocked due to too many failed 2FA attempts", userID)
	}
}

// resetRateLimit resets rate limiting for a user
func (tfs *TwoFactorService) resetRateLimit(userID string) {
	tfs.mu.Lock()
	defer tfs.mu.Unlock()

	delete(tfs.rateLimiter, userID)
}

// getRemainingBackupCodesCount returns the number of remaining backup codes
func (tfs *TwoFactorService) getRemainingBackupCodesCount(userID string) int {
	tfs.mu.RLock()
	defer tfs.mu.RUnlock()

	if userTwoFactor, exists := tfs.userSecrets[userID]; exists {
		return len(userTwoFactor.BackupCodes)
	}
	return 0
}

// GetStats returns statistics about 2FA usage
func (tfs *TwoFactorService) GetStats() map[string]interface{} {
	tfs.mu.RLock()
	defer tfs.mu.RUnlock()

	stats := map[string]interface{}{
		"total_users":   len(tfs.userSecrets),
		"enabled_users": 0,
		"rate_limited":  0,
		"blocked_users": 0,
	}

	enabledCount := 0
	rateLimitedCount := 0
	blockedCount := 0

	for _, user := range tfs.userSecrets {
		if user.Enabled {
			enabledCount++
		}
	}

	for _, limit := range tfs.rateLimiter {
		if limit.Attempts > 0 {
			rateLimitedCount++
		}
		if limit.Blocked {
			blockedCount++
		}
	}

	stats["enabled_users"] = enabledCount
	stats["rate_limited"] = rateLimitedCount
	stats["blocked_users"] = blockedCount

	return stats
}
