package config

import (
	"strings"
	"testing"
	"time"
)

const testAuthSecret = "0123456789abcdef0123456789abcdef"

// TestLoadDefaults pins the production defaults of the hardening knobs.
func TestLoadDefaults(t *testing.T) {
	t.Setenv("AUTH_SECRET", testAuthSecret)
	cfg, err := Load()
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	s := cfg.Server
	if s.ReadHeaderTimeout != 10*time.Second || s.ReadTimeout != 15*time.Second || s.WriteTimeout != 15*time.Second ||
		s.IdleTimeout != 60*time.Second || s.ShutdownTimeout != 30*time.Second || s.MaxHeaderBytes != 64<<10 ||
		s.MetricsAddr != "" || s.PprofEnabled || s.TLSEnabled {
		t.Fatalf("server defaults: %+v", s)
	}
	d := cfg.Database
	if d.MaxConnections != 25 || d.MaxIdleConnections != 12 || d.ConnMaxLifetime != 5*time.Minute ||
		d.ConnMaxIdleTime != time.Minute || d.ConnectMaxWait != 60*time.Second {
		t.Fatalf("database defaults: %+v", d)
	}
	r := cfg.RateLimit
	if r.APIRequestsPerSecond != 50 || r.APIBurst != 200 || r.LoginAttempts != 10 || r.LoginWindowSeconds != 300 ||
		r.InternalAuthFailures != 20 || r.InternalAuthFailureWindow != 5*time.Minute {
		t.Fatalf("rate-limit defaults: %+v", r)
	}
	if cfg.Auth.AllowRegistration {
		t.Fatal("self-registration must be off by default")
	}
	for _, o := range cfg.CORS.AllowedOrigins {
		if o == "*" {
			t.Fatal("wildcard CORS origin by default")
		}
	}
	if err := cfg.Validate(); err != nil {
		t.Fatalf("defaults do not validate: %v", err)
	}
}

func TestLoadReadsHardeningSettings(t *testing.T) {
	t.Setenv("AUTH_SECRET", testAuthSecret)
	t.Setenv("SHUTDOWN_TIMEOUT", "45s")
	t.Setenv("DB_MAX_CONNECTIONS", "40")
	t.Setenv("DB_MAX_IDLE_CONNECTIONS", "0")
	t.Setenv("NOVACRON_METRICS_ADDR", "127.0.0.1:9464")
	t.Setenv("NOVACRON_METRICS_PPROF", "true")
	t.Setenv("NOVACRON_API_RATE_LIMIT_RPS", "0")
	t.Setenv("NOVACRON_ALLOW_REGISTRATION", "1")
	t.Setenv("NOVACRON_TRUSTED_PROXIES", "10.0.0.0/8, 192.0.2.1")
	cfg, err := Load()
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	if cfg.Server.ShutdownTimeout != 45*time.Second || cfg.Database.MaxConnections != 40 || cfg.Database.MaxIdleConnections != 0 ||
		cfg.Server.MetricsAddr != "127.0.0.1:9464" || !cfg.Server.PprofEnabled || cfg.RateLimit.APIRequestsPerSecond != 0 ||
		!cfg.Auth.AllowRegistration || len(cfg.RateLimit.TrustedProxies) != 2 {
		t.Fatalf("settings not read: %+v", cfg)
	}
	if err := cfg.Validate(); err != nil {
		t.Fatalf("Validate: %v", err)
	}
}

// TestLoadRejectsInvalidValuesNamingTheVariable: a bad value stops startup
// with an error that names the variable, never a silent default.
func TestLoadRejectsInvalidValuesNamingTheVariable(t *testing.T) {
	cases := map[string]string{
		"API_PORT":                              "70000",
		"READ_HEADER_TIMEOUT":                   "soon",
		"WRITE_TIMEOUT":                         "0s",
		"SHUTDOWN_TIMEOUT":                      "-5s",
		"MAX_HEADER_BYTES":                      "100",
		"NOVACRON_METRICS_ADDR":                 "not-an-address",
		"NOVACRON_METRICS_PPROF":                "maybe",
		"TLS_ENABLED":                           "yes please",
		"DB_MAX_CONNECTIONS":                    "0",
		"DB_MAX_IDLE_CONNECTIONS":               "-1",
		"DB_CONNECT_MAX_WAIT":                   "forever",
		"NOVACRON_API_RATE_LIMIT_RPS":           "-1",
		"NOVACRON_API_RATE_LIMIT_BURST":         "0",
		"NOVACRON_LOGIN_RATE_LIMIT":             "ten",
		"NOVACRON_LOGIN_RATE_WINDOW_S":          "0",
		"NOVACRON_INTERNAL_AUTH_FAILURE_LIMIT":  "-3",
		"NOVACRON_INTERNAL_AUTH_FAILURE_WINDOW": "1x",
		"NOVACRON_ALLOW_REGISTRATION":           "sure",
		"NOVACRON_TRUSTED_PROXIES":              "10.0.0.0/8,proxy.example.com",
	}
	for key, value := range cases {
		t.Run(key, func(t *testing.T) {
			t.Setenv("AUTH_SECRET", testAuthSecret)
			t.Setenv(key, value)
			_, err := Load()
			if err == nil || !strings.Contains(err.Error(), key) {
				t.Fatalf("%s=%q: err=%v, want an error naming %s", key, value, err, key)
			}
		})
	}
}

func TestValidateHardeningRules(t *testing.T) {
	cases := []struct {
		name   string
		mutate func(*Config)
		want   string
	}{
		{"wildcard CORS", func(c *Config) { c.CORS.AllowedOrigins = []string{"*"} }, "CORS_ALLOWED_ORIGINS"},
		{"CORS path", func(c *Config) { c.CORS.AllowedOrigins = []string{"https://a.example.com/app"} }, "CORS_ALLOWED_ORIGINS"},
		{"CORS scheme", func(c *Config) { c.CORS.AllowedOrigins = []string{"ftp://a.example.com"} }, "CORS_ALLOWED_ORIGINS"},
		{"idle above max", func(c *Config) { c.Database.MaxConnections = 5; c.Database.MaxIdleConnections = 6 }, "DB_MAX_IDLE_CONNECTIONS"},
		{"pprof without metrics listener", func(c *Config) { c.Server.PprofEnabled = true }, "NOVACRON_METRICS_PPROF"},
		{"short migration secret", func(c *Config) { c.Fabric.MigrationSecret = strings.Repeat("a", 31) }, "NOVACRON_MIGRATION_SECRET"},
		{"short node secret", func(c *Config) {
			c.Fabric.NodeSecrets = "node-a=" + strings.Repeat("a", 64) + ", node-b=" + strings.Repeat("b", 31)
		}, `NOVACRON_NODE_SECRETS entry for node "node-b"`},
		{"production fabric over http", func(c *Config) {
			c.Environment = "production"
			c.Auth.TwoFactorEncryptionKey = strings.Repeat("k", 32)
			c.Fabric.MigrationSecret = strings.Repeat("a", 32)
			c.Fabric.PeerScheme = "http"
		}, "NOVACRON_PEER_SCHEME=https"},
		{"production join peers over http", func(c *Config) {
			c.Environment = "production"
			c.Auth.TwoFactorEncryptionKey = strings.Repeat("k", 32)
			c.Fabric.JoinPeers = "10.0.0.2:8090"
		}, "NOVACRON_ALLOW_INSECURE_PEERS=1"},
		{"template placeholder auth secret", func(c *Config) { c.Auth.Secret = "CHANGE_ME_openssl_rand_hex_32" }, "AUTH_SECRET still holds a template placeholder"},
		{"template placeholder migration secret", func(c *Config) {
			c.Fabric.MigrationSecret = "CHANGE_ME_GENERATE_WITH_OPENSSL_RAND_HEX_32"
		}, "NOVACRON_MIGRATION_SECRET still holds a template placeholder"},
		{"no hypervisors", func(c *Config) { c.VM.HypervisorAddrs = nil }, "HYPERVISOR_ADDRS"},
		{"bootstrap email without file", func(c *Config) { c.Auth.BootstrapAdminEmail = "root@example.com" }, "NOVACRON_BOOTSTRAP_ADMIN_PASSWORD_FILE"},
		{"bootstrap file without email", func(c *Config) { c.Auth.BootstrapAdminPasswordFile = "/etc/novacron/admin.password" }, "NOVACRON_BOOTSTRAP_ADMIN_EMAIL"},
		{"short 2FA key", func(c *Config) { c.Auth.TwoFactorEncryptionKey = strings.Repeat("k", 31) }, "NOVACRON_2FA_ENCRYPTION_KEY"},
		{"production without 2FA key", func(c *Config) { c.Environment = "production" }, "NOVACRON_2FA_ENCRYPTION_KEY"},
		{"bootstrap email malformed", func(c *Config) {
			c.Auth.BootstrapAdminEmail = "root"
			c.Auth.BootstrapAdminPasswordFile = "/etc/novacron/admin.password"
		}, "NOVACRON_BOOTSTRAP_ADMIN_EMAIL"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			c := validBaseConfig(testAuthSecret)
			tc.mutate(c)
			err := c.Validate()
			if err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("err=%v, want one naming %s", err, tc.want)
			}
		})
	}
	ok := validBaseConfig(testAuthSecret)
	ok.Fabric.MigrationSecret = strings.Repeat("a", 32)
	ok.Fabric.NodeSecrets = "node-a=" + strings.Repeat("a", 32) + ",malformed"
	ok.CORS.AllowedOrigins = []string{"https://console.example.com", "http://localhost:8092/"}
	if err := ok.Validate(); err != nil {
		t.Fatalf("valid config rejected: %v", err)
	}
}

// TestValidatePeerTransportByEnvironment: outside production a fabric node may
// use plain http unchanged; in production it must use https or set the
// explicit override, which InsecurePeersInProduction then reports for the
// startup warning.
func TestValidatePeerTransportByEnvironment(t *testing.T) {
	fabric := func(env, scheme string, allow bool) *Config {
		c := validBaseConfig(testAuthSecret)
		c.Environment = env
		c.Auth.TwoFactorEncryptionKey = strings.Repeat("k", 32)
		c.Fabric = FabricConfig{MigrationSecret: strings.Repeat("a", 64), JoinAddr: "10.0.0.1:8090", PeerScheme: scheme, AllowInsecurePeers: allow}
		return c
	}
	cases := []struct {
		name     string
		cfg      *Config
		wantErr  bool
		insecure bool
	}{
		{"dev over http", fabric("", "http", false), false, false},
		{"test over http", fabric("test", "http", false), false, false},
		{"production over https", fabric("production", "https", false), false, false},
		{"production over http", fabric("production", "http", false), true, true},
		{"production over http with override", fabric("production", "http", true), false, true},
		{"production single node", func() *Config {
			c := validBaseConfig(testAuthSecret)
			c.Environment = "production"
			c.Auth.TwoFactorEncryptionKey = strings.Repeat("k", 32)
			return c
		}(), false, false},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			err := tc.cfg.Validate()
			if (err != nil) != tc.wantErr {
				t.Fatalf("Validate() = %v, wantErr %v", err, tc.wantErr)
			}
			if got := tc.cfg.InsecurePeersInProduction(); got != tc.insecure {
				t.Fatalf("InsecurePeersInProduction() = %v, want %v", got, tc.insecure)
			}
		})
	}
}

func TestLoadReadsPeerTransportSettings(t *testing.T) {
	t.Setenv("AUTH_SECRET", testAuthSecret)
	t.Setenv("NOVACRON_PEER_SCHEME", " HTTPS ")
	t.Setenv("NOVACRON_JOIN_PEERS", "10.0.0.2:8090")
	t.Setenv("NOVACRON_ALLOW_INSECURE_PEERS", "1")
	cfg, err := Load()
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	if cfg.Fabric.PeerScheme != "https" || cfg.Fabric.JoinPeers != "10.0.0.2:8090" || !cfg.Fabric.AllowInsecurePeers {
		t.Fatalf("fabric = %+v", cfg.Fabric)
	}
	t.Setenv("NOVACRON_PEER_SCHEME", "htps")
	if _, err := Load(); err == nil || !strings.Contains(err.Error(), "NOVACRON_PEER_SCHEME") {
		t.Fatalf("Load with a misspelt scheme: err=%v, want one naming NOVACRON_PEER_SCHEME", err)
	}
}
