package config

import (
	"errors"
	"fmt"
	"math"
	"net"
	"net/netip"
	"net/url"
	"os"
	"slices"
	"strconv"
	"strings"
	"time"
)

// Config holds all configuration for the NovaCron system
type Config struct {
	Server    ServerConfig    `json:"server"`
	Database  DatabaseConfig  `json:"database"`
	Auth      AuthConfig      `json:"auth"`
	VM        VMConfig        `json:"vm"`
	Logging   LoggingConfig   `json:"logging"`
	CORS      CORSConfig      `json:"cors"`
	Email     EmailSettings   `json:"email"`
	RateLimit RateLimitConfig `json:"rate_limit"`
	Fabric    FabricConfig    `json:"fabric"`
	// Environment is ENVIRONMENT ("production" makes some secrets mandatory).
	Environment string `json:"environment" env:"ENVIRONMENT"`
}

// EmailSettings holds SMTP configuration for transactional email delivery
// (password reset, email verification). SMTPHost == "" disables email
// delivery; auth token routes then fail closed with 503.
type EmailSettings struct {
	SMTPHost        string `json:"smtp_host"`
	SMTPPort        int    `json:"smtp_port"`
	SMTPUsername    string `json:"smtp_username"`
	SMTPPassword    string `json:"-"`
	SMTPFromAddress string `json:"smtp_from_address"`
	SMTPFromName    string `json:"smtp_from_name"`
	SMTPUseTLS      bool   `json:"smtp_use_tls"`
	SMTPUseSSL      bool   `json:"smtp_use_ssl"`
	FrontendURL     string `json:"frontend_url"`
}

// ServerConfig holds HTTP server configuration
type ServerConfig struct {
	APIPort string `json:"api_port" env:"API_PORT" default:"8090"`
	// ReadHeaderTimeout bounds how long a client may take to send the request
	// headers (slowloris guard).
	ReadHeaderTimeout time.Duration `json:"read_header_timeout" env:"READ_HEADER_TIMEOUT" default:"10s"`
	ReadTimeout       time.Duration `json:"read_timeout" env:"READ_TIMEOUT" default:"15s"`
	WriteTimeout      time.Duration `json:"write_timeout" env:"WRITE_TIMEOUT" default:"15s"`
	IdleTimeout       time.Duration `json:"idle_timeout" env:"IDLE_TIMEOUT" default:"60s"`
	// ShutdownTimeout is the grace period in-flight requests get after
	// SIGTERM/SIGINT before their connections are closed.
	ShutdownTimeout time.Duration `json:"shutdown_timeout" env:"SHUTDOWN_TIMEOUT" default:"30s"`
	// ShutdownDrainDelay keeps serving (with /readyz answering 503) this long
	// after the first signal before the listener closes, so a load balancer
	// stops routing first. 0 closes at once.
	ShutdownDrainDelay time.Duration `json:"shutdown_drain_delay" env:"SHUTDOWN_DRAIN_DELAY" default:"0s"`
	MaxHeaderBytes     int           `json:"max_header_bytes" env:"MAX_HEADER_BYTES" default:"65536"`
	// MetricsAddr is the listen address of the separate, unauthenticated
	// Prometheus listener; empty disables it.
	MetricsAddr string `json:"metrics_addr" env:"NOVACRON_METRICS_ADDR"`
	// PprofEnabled mounts net/http/pprof under /debug/pprof/ on the metrics
	// listener (never on the API port). Off by default; requires MetricsAddr.
	PprofEnabled bool `json:"pprof_enabled" env:"NOVACRON_METRICS_PPROF" default:"false"`
	// TLSEnabled serves the API over HTTPS with TLSCertFile and TLSKeyFile.
	TLSEnabled  bool   `json:"tls_enabled" env:"TLS_ENABLED" default:"false"`
	TLSCertFile string `json:"tls_cert_file" env:"TLS_CERT_FILE"`
	TLSKeyFile  string `json:"tls_key_file" env:"TLS_KEY_FILE"`
}

// DatabaseConfig holds database configuration
type DatabaseConfig struct {
	URL                string        `json:"-" env:"DB_URL" default:"postgresql://postgres:postgres@localhost:5432/novacron"`
	MaxConnections     int           `json:"max_connections" env:"DB_MAX_CONNECTIONS" default:"25"`
	MaxIdleConnections int           `json:"max_idle_connections" env:"DB_MAX_IDLE_CONNECTIONS" default:"DB_MAX_CONNECTIONS/2"`
	ConnMaxLifetime    time.Duration `json:"conn_max_lifetime" env:"DB_CONN_MAX_LIFETIME" default:"5m"`
	ConnMaxIdleTime    time.Duration `json:"conn_max_idle_time" env:"DB_CONN_MAX_IDLE_TIME" default:"1m"`
	// ConnectMaxWait bounds how long startup keeps retrying an unreachable
	// database before the process exits non-zero.
	ConnectMaxWait time.Duration `json:"connect_max_wait" env:"DB_CONNECT_MAX_WAIT" default:"60s"`
}

// AuthConfig holds authentication configuration
type AuthConfig struct {
	Secret                string        `json:"-" env:"AUTH_SECRET" default:"changeme_in_production"`
	SessionExpiry         time.Duration `json:"session_expiry" env:"AUTH_SESSION_EXPIRY" default:"24h"`
	TokenLength           int           `json:"token_length" env:"AUTH_TOKEN_LENGTH" default:"32"`
	MaxSessionsPerUser    int           `json:"max_sessions_per_user" env:"AUTH_MAX_SESSIONS_PER_USER" default:"5"`
	PasswordMinLength     int           `json:"password_min_length" env:"AUTH_PASSWORD_MIN_LENGTH" default:"8"`
	RequirePasswordMixed  bool          `json:"require_password_mixed" env:"AUTH_REQUIRE_PASSWORD_MIXED" default:"true"`
	RequirePasswordNumber bool          `json:"require_password_number" env:"AUTH_REQUIRE_PASSWORD_NUMBER" default:"true"`
	RequirePasswordSymbol bool          `json:"require_password_symbol" env:"AUTH_REQUIRE_PASSWORD_SYMBOL" default:"true"`
	// AllowRegistration opens the unauthenticated /auth/register route. Off by
	// default; when on, each self-registered account gets its own new
	// organization and the viewer role until an admin promotes it.
	AllowRegistration bool `json:"allow_registration" env:"NOVACRON_ALLOW_REGISTRATION" default:"false"`
	// BootstrapAdminEmail and BootstrapAdminPasswordFile create the first
	// admin at startup while no admin exists (set both or neither);
	// BootstrapAdminUsername defaults to the email's local part.
	BootstrapAdminEmail        string `json:"bootstrap_admin_email" env:"NOVACRON_BOOTSTRAP_ADMIN_EMAIL"`
	BootstrapAdminUsername     string `json:"bootstrap_admin_username" env:"NOVACRON_BOOTSTRAP_ADMIN_USERNAME"`
	BootstrapAdminPasswordFile string `json:"bootstrap_admin_password_file" env:"NOVACRON_BOOTSTRAP_ADMIN_PASSWORD_FILE"`
	// TwoFactorEncryptionKey encrypts stored TOTP secrets, independent of
	// AUTH_SECRET so that secret can rotate. At least 32 bytes; required with
	// ENVIRONMENT=production; unset elsewhere falls back to AUTH_SECRET.
	TwoFactorEncryptionKey string `json:"-" env:"NOVACRON_2FA_ENCRYPTION_KEY"`
}

// minTwoFactorKeyLength is the shortest accepted NOVACRON_2FA_ENCRYPTION_KEY.
const minTwoFactorKeyLength = 32

// VMConfig holds VM management configuration
type VMConfig struct {
	StoragePath         string        `json:"storage_path" env:"STORAGE_PATH" default:"/var/lib/novacron/vms"`
	HypervisorAddrs     []string      `json:"hypervisor_addrs" env:"HYPERVISOR_ADDRS" default:"localhost:9000"`
	DefaultCPUShares    int           `json:"default_cpu_shares" env:"VM_DEFAULT_CPU_SHARES" default:"1024"`
	DefaultMemoryMB     int           `json:"default_memory_mb" env:"VM_DEFAULT_MEMORY_MB" default:"512"`
	MaxVMsPerNode       int           `json:"max_vms_per_node" env:"VM_MAX_PER_NODE" default:"100"`
	HealthCheckInterval time.Duration `json:"health_check_interval" env:"VM_HEALTH_CHECK_INTERVAL" default:"30s"`
}

// LoggingConfig holds logging configuration
type LoggingConfig struct {
	Level      string `json:"level" env:"LOG_LEVEL" default:"info"`
	Format     string `json:"format" env:"LOG_FORMAT" default:"json"`
	Output     string `json:"output" env:"LOG_OUTPUT" default:"stdout"`
	Structured bool   `json:"structured" env:"LOG_STRUCTURED" default:"true"`
	// StreamLevel is the minimum level of api-server log entries streamed to
	// /api/ws/logs clients (entries must also pass Level to be emitted at all).
	StreamLevel string `json:"stream_level" env:"LOG_STREAM_LEVEL" default:"info"`
}

// CORSConfig holds CORS configuration. Credentials are always allowed, so a
// "*" origin is rejected by Validate: every allowed origin is listed.
type CORSConfig struct {
	AllowedOrigins []string `json:"allowed_origins" env:"CORS_ALLOWED_ORIGINS" default:"http://localhost:8092,http://localhost:3001"`
	AllowedMethods []string `json:"allowed_methods" env:"CORS_ALLOWED_METHODS" default:"GET,POST,PUT,PATCH,DELETE,OPTIONS"`
	AllowedHeaders []string `json:"allowed_headers" env:"CORS_ALLOWED_HEADERS" default:"Content-Type,Authorization,X-Request-ID"`
}

// RateLimitConfig holds the general per-client API limiter (a token bucket
// per user id, or per client IP for unauthenticated callers).
type RateLimitConfig struct {
	// APIRequestsPerSecond is the sustained refill rate; 0 disables the limiter.
	APIRequestsPerSecond float64 `json:"api_requests_per_second" env:"NOVACRON_API_RATE_LIMIT_RPS" default:"50"`
	// APIBurst is the bucket size: requests a client may send at once.
	APIBurst int `json:"api_burst" env:"NOVACRON_API_RATE_LIMIT_BURST" default:"200"`
	// LoginAttempts and LoginWindowSeconds bound login, registration and
	// email-availability attempts per client IP (sliding window); 0 attempts
	// disables those limiters.
	LoginAttempts      int `json:"login_attempts" env:"NOVACRON_LOGIN_RATE_LIMIT" default:"10"`
	LoginWindowSeconds int `json:"login_window_seconds" env:"NOVACRON_LOGIN_RATE_WINDOW_S" default:"300"`
	// InternalAuthFailures is how many failed node-to-node credential checks
	// (/internal/* answered 401/403) one client IP may cause per
	// InternalAuthFailureWindow before /internal/* answers it 429; 0 disables.
	// Successful peer traffic is never counted.
	InternalAuthFailures      int           `json:"internal_auth_failures" env:"NOVACRON_INTERNAL_AUTH_FAILURE_LIMIT" default:"20"`
	InternalAuthFailureWindow time.Duration `json:"internal_auth_failure_window" env:"NOVACRON_INTERNAL_AUTH_FAILURE_WINDOW" default:"5m"`
	// TrustedProxies are the CIDRs/addresses whose X-Forwarded-For/X-Real-IP
	// the client-IP resolution believes.
	TrustedProxies []string `json:"trusted_proxies" env:"NOVACRON_TRUSTED_PROXIES"`
}

// FabricConfig holds node-to-node settings validated at startup; the fabric
// code reads the same variables at run time.
type FabricConfig struct {
	// MigrationSecret is the fabric-wide node credential; optional for a
	// single node, at least 32 characters when set.
	MigrationSecret string `json:"-" env:"NOVACRON_MIGRATION_SECRET"`
	// NodeSecrets is the per-node credential list (node-id=secret,...);
	// every secret is at least 32 characters, like MigrationSecret.
	NodeSecrets string `json:"-" env:"NOVACRON_NODE_SECRETS"`
	// PeerScheme is NOVACRON_PEER_SCHEME lower-cased: "http" (default) or
	// "https" for node-to-node API calls.
	PeerScheme string `json:"peer_scheme" env:"NOVACRON_PEER_SCHEME"`
	// JoinPeers, StaticPeers and JoinAddr are the peer settings that make
	// this node talk to other nodes (NOVACRON_JOIN_PEERS, NOVACRON_PEERS,
	// NOVACRON_JOIN_ADDR).
	JoinPeers   string `json:"join_peers" env:"NOVACRON_JOIN_PEERS"`
	StaticPeers string `json:"static_peers" env:"NOVACRON_PEERS"`
	JoinAddr    string `json:"join_addr" env:"NOVACRON_JOIN_ADDR"`
	// AllowInsecurePeers (NOVACRON_ALLOW_INSECURE_PEERS=1) lets a production
	// node exchange its fabric credentials with peers over plain http.
	AllowInsecurePeers bool `json:"allow_insecure_peers" env:"NOVACRON_ALLOW_INSECURE_PEERS"`
}

// minMigrationSecretLength is the shortest accepted NOVACRON_MIGRATION_SECRET
// or NOVACRON_NODE_SECRETS secret (openssl rand -hex 32 gives 64).
const minMigrationSecretLength = 32

// TalksToPeers reports whether this node exchanges node-to-node API calls:
// it holds a fabric credential (so it accepts joins and internal RPCs) or
// names peers or its own join address.
func (f FabricConfig) TalksToPeers() bool {
	return strings.TrimSpace(f.MigrationSecret) != "" || strings.TrimSpace(f.NodeSecrets) != "" ||
		strings.TrimSpace(f.JoinPeers) != "" || strings.TrimSpace(f.StaticPeers) != "" ||
		strings.TrimSpace(f.JoinAddr) != ""
}

// InsecurePeersInProduction reports a production node that talks to peers
// over plain http because NOVACRON_ALLOW_INSECURE_PEERS=1 allowed it; the
// server logs a warning at startup.
func (c *Config) InsecurePeersInProduction() bool {
	return c.Environment == "production" && c.Fabric.TalksToPeers() && c.Fabric.PeerScheme != "https"
}

// Load creates a new Config instance with values loaded from environment
// variables. An unparsable or out-of-range value is an error naming the
// variable, never a silent fallback to the default.
func Load() (*Config, error) {
	var env envLoader
	config := &Config{}

	// Load server configuration
	config.Server = ServerConfig{
		APIPort:            env.port("API_PORT", "8090"),
		ReadHeaderTimeout:  env.positiveDuration("READ_HEADER_TIMEOUT", 10*time.Second),
		ReadTimeout:        env.positiveDuration("READ_TIMEOUT", 15*time.Second),
		WriteTimeout:       env.positiveDuration("WRITE_TIMEOUT", 15*time.Second),
		IdleTimeout:        env.positiveDuration("IDLE_TIMEOUT", 60*time.Second),
		ShutdownTimeout:    env.positiveDuration("SHUTDOWN_TIMEOUT", 30*time.Second),
		ShutdownDrainDelay: env.nonNegativeDuration("SHUTDOWN_DRAIN_DELAY", 0),
		MaxHeaderBytes:     env.intInRange("MAX_HEADER_BYTES", 64<<10, 4<<10, 1<<20),
		MetricsAddr:        env.listenAddr("NOVACRON_METRICS_ADDR"),
		PprofEnabled:       env.boolean("NOVACRON_METRICS_PPROF", false),
		TLSEnabled:         env.boolean("TLS_ENABLED", false),
		TLSCertFile:        env.str("TLS_CERT_FILE", ""),
		TLSKeyFile:         env.str("TLS_KEY_FILE", ""),
	}

	// Load database configuration
	maxConns := env.intInRange("DB_MAX_CONNECTIONS", 25, 1, 10000)
	config.Database = DatabaseConfig{
		URL:                env.str("DB_URL", "postgresql://postgres:postgres@localhost:5432/novacron"),
		MaxConnections:     maxConns,
		MaxIdleConnections: env.intInRange("DB_MAX_IDLE_CONNECTIONS", max(maxConns/2, 1), 0, 10000),
		ConnMaxLifetime:    env.positiveDuration("DB_CONN_MAX_LIFETIME", 5*time.Minute),
		ConnMaxIdleTime:    env.positiveDuration("DB_CONN_MAX_IDLE_TIME", 1*time.Minute),
		ConnectMaxWait:     env.positiveDuration("DB_CONNECT_MAX_WAIT", 60*time.Second),
	}

	// Load auth configuration
	authSecret := env.str("AUTH_SECRET", "changeme_in_production")
	if authSecret == "changeme_in_production" {
		return nil, fmt.Errorf("AUTH_SECRET must be set to a secure value in production")
	}

	config.Auth = AuthConfig{
		Secret:                     authSecret,
		SessionExpiry:              env.positiveDuration("AUTH_SESSION_EXPIRY", 24*time.Hour),
		TokenLength:                env.intInRange("AUTH_TOKEN_LENGTH", 32, 16, 1024),
		MaxSessionsPerUser:         env.intInRange("AUTH_MAX_SESSIONS_PER_USER", 5, 1, 1000),
		PasswordMinLength:          env.intInRange("AUTH_PASSWORD_MIN_LENGTH", 8, 0, 1024),
		RequirePasswordMixed:       env.boolean("AUTH_REQUIRE_PASSWORD_MIXED", true),
		RequirePasswordNumber:      env.boolean("AUTH_REQUIRE_PASSWORD_NUMBER", true),
		RequirePasswordSymbol:      env.boolean("AUTH_REQUIRE_PASSWORD_SYMBOL", true),
		AllowRegistration:          env.boolean("NOVACRON_ALLOW_REGISTRATION", false),
		BootstrapAdminEmail:        strings.TrimSpace(os.Getenv("NOVACRON_BOOTSTRAP_ADMIN_EMAIL")),
		BootstrapAdminUsername:     strings.TrimSpace(os.Getenv("NOVACRON_BOOTSTRAP_ADMIN_USERNAME")),
		BootstrapAdminPasswordFile: strings.TrimSpace(os.Getenv("NOVACRON_BOOTSTRAP_ADMIN_PASSWORD_FILE")),
		TwoFactorEncryptionKey:     os.Getenv("NOVACRON_2FA_ENCRYPTION_KEY"),
	}
	config.Environment = strings.ToLower(strings.TrimSpace(os.Getenv("ENVIRONMENT")))

	// Load VM configuration
	config.VM = VMConfig{
		StoragePath:         env.str("STORAGE_PATH", "/var/lib/novacron/vms"),
		HypervisorAddrs:     env.list("HYPERVISOR_ADDRS", "localhost:9000"),
		DefaultCPUShares:    env.intInRange("VM_DEFAULT_CPU_SHARES", 1024, 1, 1<<20),
		DefaultMemoryMB:     env.intInRange("VM_DEFAULT_MEMORY_MB", 512, 1, 1<<30),
		MaxVMsPerNode:       env.intInRange("VM_MAX_PER_NODE", 100, 1, 1<<20),
		HealthCheckInterval: env.positiveDuration("VM_HEALTH_CHECK_INTERVAL", 30*time.Second),
	}

	// Load email configuration (SMTP_HOST empty disables email delivery)
	config.Email = EmailSettings{
		SMTPHost:        env.str("SMTP_HOST", ""),
		SMTPPort:        env.intInRange("SMTP_PORT", 587, 1, 65535),
		SMTPUsername:    env.str("SMTP_USERNAME", ""),
		SMTPPassword:    os.Getenv("SMTP_PASSWORD"),
		SMTPFromAddress: env.str("SMTP_FROM_ADDRESS", "notifications@novacron.local"),
		SMTPFromName:    env.str("SMTP_FROM_NAME", "NovaCron"),
		SMTPUseTLS:      env.boolean("SMTP_USE_TLS", true),
		SMTPUseSSL:      env.boolean("SMTP_USE_SSL", false),
		FrontendURL:     env.str("FRONTEND_URL", "http://localhost:8092"),
	}

	// Load logging configuration
	config.Logging = LoggingConfig{
		Level:       env.str("LOG_LEVEL", "info"),
		Format:      env.str("LOG_FORMAT", "json"),
		Output:      env.str("LOG_OUTPUT", "stdout"),
		Structured:  env.boolean("LOG_STRUCTURED", true),
		StreamLevel: env.str("LOG_STREAM_LEVEL", "info"),
	}

	// Load CORS configuration
	config.CORS = CORSConfig{
		AllowedOrigins: env.list("CORS_ALLOWED_ORIGINS", "http://localhost:8092,http://localhost:3001"),
		AllowedMethods: env.list("CORS_ALLOWED_METHODS", "GET,POST,PUT,PATCH,DELETE,OPTIONS"),
		AllowedHeaders: env.list("CORS_ALLOWED_HEADERS", "Content-Type,Authorization,X-Request-ID"),
	}

	// Load the general API rate limiter
	config.RateLimit = RateLimitConfig{
		APIRequestsPerSecond:      env.nonNegativeFloat("NOVACRON_API_RATE_LIMIT_RPS", 50),
		APIBurst:                  env.intInRange("NOVACRON_API_RATE_LIMIT_BURST", 200, 1, 1<<20),
		LoginAttempts:             env.intInRange("NOVACRON_LOGIN_RATE_LIMIT", 10, 0, 1<<20),
		LoginWindowSeconds:        env.intInRange("NOVACRON_LOGIN_RATE_WINDOW_S", 300, 1, 86400),
		InternalAuthFailures:      env.intInRange("NOVACRON_INTERNAL_AUTH_FAILURE_LIMIT", 20, 0, 1<<20),
		InternalAuthFailureWindow: env.positiveDuration("NOVACRON_INTERNAL_AUTH_FAILURE_WINDOW", 5*time.Minute),
		TrustedProxies:            env.prefixList("NOVACRON_TRUSTED_PROXIES"),
	}

	config.Fabric = FabricConfig{
		MigrationSecret:    os.Getenv("NOVACRON_MIGRATION_SECRET"),
		NodeSecrets:        os.Getenv("NOVACRON_NODE_SECRETS"),
		PeerScheme:         env.peerScheme("NOVACRON_PEER_SCHEME"),
		JoinPeers:          strings.TrimSpace(os.Getenv("NOVACRON_JOIN_PEERS")),
		StaticPeers:        strings.TrimSpace(os.Getenv("NOVACRON_PEERS")),
		JoinAddr:           strings.TrimSpace(os.Getenv("NOVACRON_JOIN_ADDR")),
		AllowInsecurePeers: env.boolean("NOVACRON_ALLOW_INSECURE_PEERS", false),
	}

	if err := errors.Join(env.errs...); err != nil {
		return nil, err
	}
	return config, nil
}

// Validate checks if the configuration is valid
func (c *Config) Validate() error {
	if c.Auth.Secret == "" || c.Auth.Secret == "changeme_in_production" || len(c.Auth.Secret) < 16 {
		return fmt.Errorf("AUTH_SECRET must be set to a strong secret of at least 16 characters")
	}
	// A value copied unchanged from an env template ("CHANGE_ME_...") is long
	// enough to pass the length floors but is public.
	for name, v := range map[string]string{
		"AUTH_SECRET": c.Auth.Secret, "NOVACRON_MIGRATION_SECRET": c.Fabric.MigrationSecret,
		"NOVACRON_NODE_SECRETS": c.Fabric.NodeSecrets, "NOVACRON_2FA_ENCRYPTION_KEY": c.Auth.TwoFactorEncryptionKey,
	} {
		if l := strings.ToLower(v); strings.Contains(l, "change_me") || strings.Contains(l, "changeme") {
			return fmt.Errorf("%s still holds a template placeholder; generate it with openssl rand -hex 32", name)
		}
	}

	if k := c.Auth.TwoFactorEncryptionKey; k != "" && len(k) < minTwoFactorKeyLength {
		return fmt.Errorf("NOVACRON_2FA_ENCRYPTION_KEY must be at least %d bytes (generate it with openssl rand -hex 32)", minTwoFactorKeyLength)
	}
	if c.Environment == "production" && c.Auth.TwoFactorEncryptionKey == "" {
		return fmt.Errorf("NOVACRON_2FA_ENCRYPTION_KEY is required when ENVIRONMENT=production")
	}

	if (c.Auth.BootstrapAdminEmail == "") != (c.Auth.BootstrapAdminPasswordFile == "") {
		return fmt.Errorf("NOVACRON_BOOTSTRAP_ADMIN_EMAIL and NOVACRON_BOOTSTRAP_ADMIN_PASSWORD_FILE must be set together")
	}
	if e := c.Auth.BootstrapAdminEmail; e != "" && (!strings.Contains(e, "@") || strings.ContainsAny(e, " \t")) {
		return fmt.Errorf("NOVACRON_BOOTSTRAP_ADMIN_EMAIL %q is not an email address", e)
	}

	if c.Auth.PasswordMinLength < 6 {
		return fmt.Errorf("AUTH_PASSWORD_MIN_LENGTH must be at least 6")
	}

	if c.Database.URL == "" {
		return fmt.Errorf("DB_URL must be set")
	}

	if c.Database.MaxConnections > 0 && c.Database.MaxIdleConnections > c.Database.MaxConnections {
		return fmt.Errorf("DB_MAX_IDLE_CONNECTIONS (%d) must not exceed DB_MAX_CONNECTIONS (%d)", c.Database.MaxIdleConnections, c.Database.MaxConnections)
	}

	if c.Server.TLSEnabled && (c.Server.TLSCertFile == "" || c.Server.TLSKeyFile == "") {
		return fmt.Errorf("TLS_ENABLED requires TLS_CERT_FILE and TLS_KEY_FILE")
	}

	if c.Server.PprofEnabled && c.Server.MetricsAddr == "" {
		return fmt.Errorf("NOVACRON_METRICS_PPROF requires NOVACRON_METRICS_ADDR: profiling is served only on the private metrics listener")
	}

	// The CORS handler always allows credentials; a wildcard origin together
	// with credentials would let any site read authenticated responses.
	for _, origin := range c.CORS.AllowedOrigins {
		if origin == "*" {
			return fmt.Errorf("CORS_ALLOWED_ORIGINS must list origins explicitly: \"*\" is not allowed because credentials are allowed")
		}
		if u, err := url.Parse(origin); err != nil || (u.Scheme != "http" && u.Scheme != "https") || u.Host == "" || (u.Path != "" && u.Path != "/") {
			return fmt.Errorf("CORS_ALLOWED_ORIGINS entry %q is not an origin (scheme://host[:port])", origin)
		}
	}

	if c.RateLimit.APIRequestsPerSecond < 0 || math.IsNaN(c.RateLimit.APIRequestsPerSecond) || math.IsInf(c.RateLimit.APIRequestsPerSecond, 0) {
		return fmt.Errorf("NOVACRON_API_RATE_LIMIT_RPS must be a finite number >= 0")
	}

	if s := c.Fabric.MigrationSecret; s != "" && len(s) < minMigrationSecretLength {
		return fmt.Errorf("NOVACRON_MIGRATION_SECRET must be at least %d characters (generate it with openssl rand -hex 32)", minMigrationSecretLength)
	}
	// Same floor for every per-node credential; the secret itself is never
	// echoed. Malformed entries are left to the server, which drops and logs
	// them (they never authenticate anything).
	for _, entry := range strings.Split(c.Fabric.NodeSecrets, ",") {
		id, secret, ok := strings.Cut(strings.TrimSpace(entry), "=")
		id, secret = strings.TrimSpace(id), strings.TrimSpace(secret)
		if ok && id != "" && secret != "" && len(secret) < minMigrationSecretLength {
			return fmt.Errorf("NOVACRON_NODE_SECRETS entry for node %q must be at least %d characters (generate it with openssl rand -hex 32)", id, minMigrationSecretLength)
		}
	}
	// Fabric credentials and node-to-node bodies must not travel in clear
	// text in production.
	if c.InsecurePeersInProduction() && !c.Fabric.AllowInsecurePeers {
		return fmt.Errorf("ENVIRONMENT=production and this node talks to fabric peers (NOVACRON_MIGRATION_SECRET, NOVACRON_NODE_SECRETS, NOVACRON_JOIN_PEERS, NOVACRON_PEERS or NOVACRON_JOIN_ADDR is set) over plain http: set NOVACRON_PEER_SCHEME=https with TLS_ENABLED=true, TLS_CERT_FILE and TLS_KEY_FILE on every node (NOVACRON_PEER_CA_FILE for a private CA), or NOVACRON_ALLOW_INSECURE_PEERS=1 to accept clear-text node-to-node traffic")
	}

	if len(c.VM.HypervisorAddrs) == 0 {
		return fmt.Errorf("HYPERVISOR_ADDRS must list at least one address")
	}

	validLogLevels := []string{"debug", "info", "warn", "error"}
	if !slices.Contains(validLogLevels, c.Logging.Level) {
		return fmt.Errorf("LOG_LEVEL must be one of: %s", strings.Join(validLogLevels, ", "))
	}
	// Empty means the Load default (info) for configs built without Load.
	if c.Logging.StreamLevel != "" && !slices.Contains(validLogLevels, c.Logging.StreamLevel) {
		return fmt.Errorf("LOG_STREAM_LEVEL must be one of: %s", strings.Join(validLogLevels, ", "))
	}

	return nil
}

// envLoader reads environment variables and records one error per variable
// whose value does not parse or is out of range; Load reports them together.
// Error text names the variable and the expected form; values are echoed only
// for non-secret numeric, boolean and duration settings.
type envLoader struct {
	errs []error
}

func (e *envLoader) fail(key, format string, args ...any) {
	e.errs = append(e.errs, fmt.Errorf("%s: %s", key, fmt.Sprintf(format, args...)))
}

func (e *envLoader) str(key, defaultValue string) string {
	if value := os.Getenv(key); value != "" {
		return value
	}
	return defaultValue
}

func (e *envLoader) list(key, defaultValue string) []string {
	parts := strings.Split(e.str(key, defaultValue), ",")
	out := parts[:0]
	for _, p := range parts {
		if p = strings.TrimSpace(p); p != "" {
			out = append(out, p)
		}
	}
	return out
}

func (e *envLoader) intInRange(key string, defaultValue, lo, hi int) int {
	value := strings.TrimSpace(os.Getenv(key))
	if value == "" {
		return defaultValue
	}
	n, err := strconv.Atoi(value)
	if err != nil {
		e.fail(key, "%q is not an integer", value)
		return defaultValue
	}
	if n < lo || n > hi {
		e.fail(key, "%d is outside [%d, %d]", n, lo, hi)
		return defaultValue
	}
	return n
}

func (e *envLoader) nonNegativeFloat(key string, defaultValue float64) float64 {
	value := strings.TrimSpace(os.Getenv(key))
	if value == "" {
		return defaultValue
	}
	f, err := strconv.ParseFloat(value, 64)
	if err != nil || f < 0 || math.IsNaN(f) || math.IsInf(f, 0) {
		e.fail(key, "%q is not a finite number >= 0", value)
		return defaultValue
	}
	return f
}

// peerScheme reads NOVACRON_PEER_SCHEME: "http" (default) or "https", any
// case. netutil.PeerScheme treats every other value as http, so a typo such
// as "htps" would silently send credentials in clear text; it is an error.
func (e *envLoader) peerScheme(key string) string {
	value := strings.ToLower(strings.TrimSpace(os.Getenv(key)))
	switch value {
	case "":
		return "http"
	case "http", "https":
		return value
	}
	e.fail(key, "%q is not http or https", value)
	return "http"
}

func (e *envLoader) boolean(key string, defaultValue bool) bool {
	value := strings.TrimSpace(os.Getenv(key))
	if value == "" {
		return defaultValue
	}
	b, err := strconv.ParseBool(value)
	if err != nil {
		e.fail(key, "%q is not a boolean (true/false)", value)
		return defaultValue
	}
	return b
}

func (e *envLoader) positiveDuration(key string, defaultValue time.Duration) time.Duration {
	value := strings.TrimSpace(os.Getenv(key))
	if value == "" {
		return defaultValue
	}
	d, err := time.ParseDuration(value)
	if err != nil {
		e.fail(key, "%q is not a Go duration (e.g. 30s, 5m)", value)
		return defaultValue
	}
	if d <= 0 {
		e.fail(key, "%s must be greater than zero", value)
		return defaultValue
	}
	return d
}

func (e *envLoader) port(key, defaultValue string) string {
	value := strings.TrimSpace(os.Getenv(key))
	if value == "" {
		return defaultValue
	}
	if n, err := strconv.Atoi(value); err != nil || n < 0 || n > 65535 {
		e.fail(key, "%q is not a TCP port (0-65535)", value)
		return defaultValue
	}
	return value
}

// listenAddr validates an optional host:port listen address.
func (e *envLoader) listenAddr(key string) string {
	value := strings.TrimSpace(os.Getenv(key))
	if value == "" {
		return ""
	}
	_, p, err := net.SplitHostPort(value)
	if n, perr := strconv.Atoi(p); err != nil || perr != nil || n < 0 || n > 65535 {
		e.fail(key, "%q is not a host:port listen address (e.g. :9100 or 127.0.0.1:9100)", value)
		return ""
	}
	return value
}

// prefixList validates an optional comma-separated list of CIDRs or bare IP
// addresses (NOVACRON_TRUSTED_PROXIES); an entry that is neither is an error
// instead of being silently skipped.
func (e *envLoader) prefixList(key string) []string {
	var out []string
	for _, entry := range e.list(key, "") {
		if _, err := netip.ParsePrefix(entry); err == nil {
			out = append(out, entry)
			continue
		}
		if _, err := netip.ParseAddr(entry); err == nil {
			out = append(out, entry)
			continue
		}
		e.fail(key, "%q is not a CIDR or IP address", entry)
	}
	return out
}

func (e *envLoader) nonNegativeDuration(key string, defaultValue time.Duration) time.Duration {
	value := strings.TrimSpace(os.Getenv(key))
	if value == "" {
		return defaultValue
	}
	d, err := time.ParseDuration(value)
	if err != nil || d < 0 {
		e.fail(key, "%q is not a Go duration >= 0 (e.g. 0s, 10s)", value)
		return defaultValue
	}
	return d
}
