package config

import "testing"

// validBaseConfig returns a Config that passes every Validate() check except
// whatever the caller overrides on Auth.Secret. Keeps the secret-strength
// assertions isolated from the other validation rules.
func validBaseConfig(secret string) *Config {
	return &Config{
		Auth: AuthConfig{
			Secret:            secret,
			PasswordMinLength: 8,
		},
		Database: DatabaseConfig{
			URL: "postgresql://postgres:postgres@localhost:5432/novacron",
		},
		VM: VMConfig{
			HypervisorAddrs: []string{"localhost:9000"},
		},
		Logging: LoggingConfig{
			Level: "info",
		},
	}
}

func TestValidate_RejectsInsecureAuthSecret(t *testing.T) {
	cases := []struct {
		name    string
		secret  string
		wantErr bool
	}{
		{"empty", "", true},
		{"literal default", "changeme_in_production", true},
		{"too short", "abc1", true},
		{"strong secret", "0123456789abcdef0123456789ABCDEF", false},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			err := validBaseConfig(tc.secret).Validate()
			if tc.wantErr && err == nil {
				t.Errorf("Validate() with secret %q = nil error, want error", tc.secret)
			}
			if !tc.wantErr && err != nil {
				t.Errorf("Validate() with secret %q = %v, want nil", tc.secret, err)
			}
		})
	}
}

func TestValidate_TLSRequiresCertAndKey(t *testing.T) {
	const secret = "0123456789abcdef0123456789ABCDEF"
	cases := []struct {
		name      string
		server    ServerConfig
		wantError bool
	}{
		{"disabled without files", ServerConfig{}, false},
		{"enabled with both files", ServerConfig{TLSEnabled: true, TLSCertFile: "/etc/novacron/tls.crt", TLSKeyFile: "/etc/novacron/tls.key"}, false},
		{"enabled without key", ServerConfig{TLSEnabled: true, TLSCertFile: "/etc/novacron/tls.crt"}, true},
		{"enabled without cert", ServerConfig{TLSEnabled: true, TLSKeyFile: "/etc/novacron/tls.key"}, true},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			cfg := validBaseConfig(secret)
			cfg.Server = tc.server
			err := cfg.Validate()
			if tc.wantError && (err == nil || err.Error() != "TLS_ENABLED requires TLS_CERT_FILE and TLS_KEY_FILE") {
				t.Errorf("Validate() = %v, want the TLS_ENABLED error", err)
			}
			if !tc.wantError && err != nil {
				t.Errorf("Validate() = %v, want nil", err)
			}
		})
	}
}

func TestLoad_ReadsTLSSettings(t *testing.T) {
	t.Setenv("AUTH_SECRET", "0123456789abcdef0123456789ABCDEF")
	t.Setenv("TLS_ENABLED", "true")
	t.Setenv("TLS_CERT_FILE", "/etc/novacron/tls.crt")
	t.Setenv("TLS_KEY_FILE", "/etc/novacron/tls.key")
	cfg, err := Load()
	if err != nil {
		t.Fatal(err)
	}
	if !cfg.Server.TLSEnabled || cfg.Server.TLSCertFile != "/etc/novacron/tls.crt" || cfg.Server.TLSKeyFile != "/etc/novacron/tls.key" {
		t.Errorf("Load() server config = %+v", cfg.Server)
	}
}
