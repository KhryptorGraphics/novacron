// Package novacron provides a Go SDK for the NovaCron VM management platform
// Package novacron is the Go client of the NovaCron api-server REST API
// (backend/cmd/api-server): sessions, virtual machines and their backups, the
// compute fabric and its billing, and the capacity marketplace.
//
//	c, err := novacron.NewClient("http://10.0.0.5:8090")
//	_, err = c.Login(ctx, "admin@example.com", password)
//	vms, err := c.ListVMs(ctx)
//
// Every method answers *APIError when the server rejects a request; its
// Message is the server's reason.
package novacron

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"strings"
	"sync"
	"time"
)

// Client represents the NovaCron API client
// TrustedOperatorHeader is the opt-in marker the fabric job submit route
// requires: the job runs as a native process on a fabric node. It states
// intent only; the server still checks the caller's role.
const TrustedOperatorHeader = "X-NovaCron-Trusted-Operator"

// maxErrorBody bounds how much of an error answer is read.
const maxErrorBody = 64 << 10

// Client talks to one api-server. It is safe for concurrent use.
type Client struct {
	baseURL    string
	httpClient *http.Client
	apiToken   string
	userAgent  string
}

// ClientConfig holds configuration for the NovaCron client
type ClientConfig struct {
	BaseURL   string
	APIToken  string
	Username  string
	Password  string
	Timeout   time.Duration
	UserAgent string
	mu           sync.RWMutex
	token        string
	refreshToken string
	expiresAt    time.Time
}

// NewClient creates a new NovaCron client
func NewClient(config ClientConfig) (*Client, error) {
	if config.BaseURL == "" {
		return nil, fmt.Errorf("base URL is required")
	}

	timeout := config.Timeout
	if timeout == 0 {
		timeout = 30 * time.Second
	}

	userAgent := config.UserAgent
	if userAgent == "" {
		userAgent = "NovaCron-Go-SDK/1.0.0"
	}

	client := &Client{
		baseURL: config.BaseURL,
		httpClient: &http.Client{
			Timeout: timeout,
		},
		apiToken:  config.APIToken,
		userAgent: userAgent,
	}
// Option configures a Client.
type Option func(*Client)

	return client, nil
// WithHTTPClient replaces the default HTTP client (30 s timeout).
func WithHTTPClient(hc *http.Client) Option {
	return func(c *Client) { c.httpClient = hc }
}

// SetAPIToken sets the API token for authentication
func (c *Client) SetAPIToken(token string) {
	c.apiToken = token
// WithToken starts the client with an existing access token.
func WithToken(token string) Option {
	return func(c *Client) { c.token = token }
}

// request performs an HTTP request
func (c *Client) request(ctx context.Context, method, path string, body interface{}, result interface{}) error {
	var reqBody io.Reader
	if body != nil {
		jsonBody, err := json.Marshal(body)
		if err != nil {
			return fmt.Errorf("failed to marshal request body: %w", err)
		}
		reqBody = bytes.NewBuffer(jsonBody)
	}

	url := c.baseURL + path
	req, err := http.NewRequestWithContext(ctx, method, url, reqBody)
	if err != nil {
		return fmt.Errorf("failed to create request: %w", err)
	}

	// Set headers
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Accept", "application/json")
	req.Header.Set("User-Agent", c.userAgent)

	if c.apiToken != "" {
		req.Header.Set("Authorization", "Bearer "+c.apiToken)
	}

	// Perform request
	resp, err := c.httpClient.Do(req)
// NewClient returns a client for an http:// or https:// server URL.
func NewClient(serverURL string, opts ...Option) (*Client, error) {
	u, err := url.Parse(serverURL)
	if err != nil {
		return fmt.Errorf("request failed: %w", err)
	}
	defer resp.Body.Close()

	// Check status code
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		bodyBytes, _ := io.ReadAll(resp.Body)
		return fmt.Errorf("HTTP %d: %s", resp.StatusCode, string(bodyBytes))
	}

	// Parse response
	if result != nil {
		bodyBytes, err := io.ReadAll(resp.Body)
		if err != nil {
			return fmt.Errorf("failed to read response: %w", err)
		}

		if len(bodyBytes) > 0 {
			if err := json.Unmarshal(bodyBytes, result); err != nil {
				return fmt.Errorf("failed to parse response: %w", err)
			}
		}
	}

	return nil
}

// VM Management Methods

// CreateVM creates a new VM
func (c *Client) CreateVM(ctx context.Context, req *CreateVMRequest) (*VM, error) {
	var vm VM
	if err := c.request(ctx, "POST", "/api/vms", req, &vm); err != nil {
		return nil, fmt.Errorf("failed to create VM: %w", err)
	}
	return &vm, nil
}

// GetVM retrieves a VM by ID
func (c *Client) GetVM(ctx context.Context, vmID string) (*VM, error) {
	var vm VM
	if err := c.request(ctx, "GET", fmt.Sprintf("/api/vms/%s", vmID), nil, &vm); err != nil {
		return nil, fmt.Errorf("failed to get VM: %w", err)
	}
	return &vm, nil
}

// ListVMs lists VMs with optional filtering
func (c *Client) ListVMs(ctx context.Context, opts *ListVMOptions) ([]*VM, error) {
	path := "/api/vms"
	if opts != nil {
		params := url.Values{}
		if opts.TenantID != "" {
			params.Set("tenant_id", opts.TenantID)
		}
		if opts.State != "" {
			params.Set("state", opts.State)
		}
		if opts.NodeID != "" {
			params.Set("node_id", opts.NodeID)
		}
		if len(params) > 0 {
			path += "?" + params.Encode()
		}
		return nil, fmt.Errorf("novacron: invalid server URL %q: %w", serverURL, err)
	}

	var vms []*VM
	if err := c.request(ctx, "GET", path, nil, &vms); err != nil {
		return nil, fmt.Errorf("failed to list VMs: %w", err)
	if (u.Scheme != "http" && u.Scheme != "https") || u.Host == "" {
		return nil, fmt.Errorf("novacron: invalid server URL %q: want http://host:port or https://host:port", serverURL)
	}
	return vms, nil
}

// UpdateVM updates VM configuration
func (c *Client) UpdateVM(ctx context.Context, vmID string, updates *UpdateVMRequest) (*VM, error) {
	var vm VM
	if err := c.request(ctx, "PUT", fmt.Sprintf("/api/vms/%s", vmID), updates, &vm); err != nil {
		return nil, fmt.Errorf("failed to update VM: %w", err)
	c := &Client{
		baseURL:    strings.TrimRight(serverURL, "/"),
		httpClient: &http.Client{Timeout: 30 * time.Second},
	}
	return &vm, nil
}

// DeleteVM deletes a VM
func (c *Client) DeleteVM(ctx context.Context, vmID string) error {
	if err := c.request(ctx, "DELETE", fmt.Sprintf("/api/vms/%s", vmID), nil, nil); err != nil {
		return fmt.Errorf("failed to delete VM: %w", err)
	for _, opt := range opts {
		opt(c)
	}
	return nil
	return c, nil
}

// VM Lifecycle Methods

// StartVM starts a VM
func (c *Client) StartVM(ctx context.Context, vmID string) error {
	if err := c.request(ctx, "POST", fmt.Sprintf("/api/vms/%s/start", vmID), nil, nil); err != nil {
		return fmt.Errorf("failed to start VM: %w", err)
	}
	return nil
// Token returns the current access token ("" before Login).
func (c *Client) Token() string {
	c.mu.RLock()
	defer c.mu.RUnlock()
	return c.token
}

// StopVM stops a VM
func (c *Client) StopVM(ctx context.Context, vmID string, force bool) error {
	body := map[string]bool{"force": force}
	if err := c.request(ctx, "POST", fmt.Sprintf("/api/vms/%s/stop", vmID), body, nil); err != nil {
		return fmt.Errorf("failed to stop VM: %w", err)
	}
	return nil
// SetToken replaces the access token, for example one stored by a previous
// process.
func (c *Client) SetToken(token string) {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.token = token
}

// RestartVM restarts a VM
func (c *Client) RestartVM(ctx context.Context, vmID string) error {
	if err := c.request(ctx, "POST", fmt.Sprintf("/api/vms/%s/restart", vmID), nil, nil); err != nil {
		return fmt.Errorf("failed to restart VM: %w", err)
	}
	return nil
// APIError is a non-2xx answer.
type APIError struct {
	StatusCode int
	// Message is the server's reason ({"error":"..."} or {"message":"..."}),
	// or the raw body when it carried neither.
	Message string
}

// PauseVM pauses a VM
func (c *Client) PauseVM(ctx context.Context, vmID string) error {
	if err := c.request(ctx, "POST", fmt.Sprintf("/api/vms/%s/pause", vmID), nil, nil); err != nil {
		return fmt.Errorf("failed to pause VM: %w", err)
func (e *APIError) Error() string {
	if e.Message == "" {
		return fmt.Sprintf("novacron: HTTP %d %s", e.StatusCode, http.StatusText(e.StatusCode))
	}
	return nil
	return fmt.Sprintf("novacron: HTTP %d: %s", e.StatusCode, e.Message)
}

// ResumeVM resumes a paused VM
func (c *Client) ResumeVM(ctx context.Context, vmID string) error {
	if err := c.request(ctx, "POST", fmt.Sprintf("/api/vms/%s/resume", vmID), nil, nil); err != nil {
		return fmt.Errorf("failed to resume VM: %w", err)
	}
	return nil
// IsNotFound reports whether err is a 404 answer. The server also answers 404
// for resources outside the caller's organization.
func IsNotFound(err error) bool {
	var apiErr *APIError
	return errors.As(err, &apiErr) && apiErr.StatusCode == http.StatusNotFound
}

// Metrics and Monitoring

// GetVMMetrics retrieves VM metrics
func (c *Client) GetVMMetrics(ctx context.Context, vmID string, opts *MetricsOptions) (*VMMetrics, error) {
	path := fmt.Sprintf("/api/vms/%s/metrics", vmID)
	if opts != nil {
		params := url.Values{}
		if !opts.StartTime.IsZero() {
			params.Set("start", opts.StartTime.Format(time.RFC3339))
		}
		if !opts.EndTime.IsZero() {
			params.Set("end", opts.EndTime.Format(time.RFC3339))
		}
		if len(params) > 0 {
			path += "?" + params.Encode()
		}
	}

	var metrics VMMetrics
	if err := c.request(ctx, "GET", path, nil, &metrics); err != nil {
		return nil, fmt.Errorf("failed to get VM metrics: %w", err)
// do sends one request and decodes a JSON answer into out (when non-nil and
// the answer has a body). It reports whether the answer was 204 No Content.
func (c *Client) do(ctx context.Context, method, path string, query url.Values, body, out interface{}, header http.Header) (noContent bool, err error) {
	reqURL := c.baseURL + path
	if len(query) > 0 {
		reqURL += "?" + query.Encode()
	}
	return &metrics, nil
}

// GetSystemMetrics retrieves system-wide metrics
func (c *Client) GetSystemMetrics(ctx context.Context, opts *SystemMetricsOptions) (*SystemMetrics, error) {
	path := "/api/metrics/system"
	if opts != nil {
		params := url.Values{}
		if opts.NodeID != "" {
			params.Set("node_id", opts.NodeID)
		}
		if !opts.StartTime.IsZero() {
			params.Set("start", opts.StartTime.Format(time.RFC3339))
		}
		if !opts.EndTime.IsZero() {
			params.Set("end", opts.EndTime.Format(time.RFC3339))
		}
		if len(params) > 0 {
			path += "?" + params.Encode()
	var reader io.Reader
	if body != nil {
		data, err := json.Marshal(body)
		if err != nil {
			return false, fmt.Errorf("novacron: encode request: %w", err)
		}
	}

	var metrics SystemMetrics
	if err := c.request(ctx, "GET", path, nil, &metrics); err != nil {
		return nil, fmt.Errorf("failed to get system metrics: %w", err)
		reader = bytes.NewReader(data)
	}
	return &metrics, nil
}

// Migration Methods

// MigrateVM migrates a VM to another node
func (c *Client) MigrateVM(ctx context.Context, vmID string, req *MigrationRequest) (*Migration, error) {
	var migration Migration
	if err := c.request(ctx, "POST", fmt.Sprintf("/api/vms/%s/migrate", vmID), req, &migration); err != nil {
		return nil, fmt.Errorf("failed to migrate VM: %w", err)
	req, err := http.NewRequestWithContext(ctx, method, reqURL, reader)
	if err != nil {
		return false, fmt.Errorf("novacron: %w", err)
	}
	return &migration, nil
}

// GetMigration retrieves migration status
func (c *Client) GetMigration(ctx context.Context, migrationID string) (*Migration, error) {
	var migration Migration
	if err := c.request(ctx, "GET", fmt.Sprintf("/api/migrations/%s", migrationID), nil, &migration); err != nil {
		return nil, fmt.Errorf("failed to get migration: %w", err)
	req.Header.Set("Accept", "application/json")
	if body != nil {
		req.Header.Set("Content-Type", "application/json")
	}
	return &migration, nil
}

// ListMigrations lists migrations with optional filtering
func (c *Client) ListMigrations(ctx context.Context, opts *ListMigrationOptions) ([]*Migration, error) {
	path := "/api/migrations"
	if opts != nil {
		params := url.Values{}
		if opts.VMID != "" {
			params.Set("vm_id", opts.VMID)
		}
		if opts.Status != "" {
			params.Set("status", opts.Status)
		}
		if len(params) > 0 {
			path += "?" + params.Encode()
	for k, vs := range header {
		for _, v := range vs {
			req.Header.Add(k, v)
		}
	}

	var migrations []*Migration
	if err := c.request(ctx, "GET", path, nil, &migrations); err != nil {
		return nil, fmt.Errorf("failed to list migrations: %w", err)
	}
	return migrations, nil
}

// CancelMigration cancels an ongoing migration
func (c *Client) CancelMigration(ctx context.Context, migrationID string) error {
	if err := c.request(ctx, "POST", fmt.Sprintf("/api/migrations/%s/cancel", migrationID), nil, nil); err != nil {
		return fmt.Errorf("failed to cancel migration: %w", err)
	}
	return nil
}

// Template Methods

// CreateVMTemplate creates a VM template
func (c *Client) CreateVMTemplate(ctx context.Context, template *VMTemplate) (*VMTemplate, error) {
	var result VMTemplate
	if err := c.request(ctx, "POST", "/api/templates", template, &result); err != nil {
		return nil, fmt.Errorf("failed to create template: %w", err)
	if token := c.Token(); token != "" {
		req.Header.Set("Authorization", "Bearer "+token)
	}
	return &result, nil
}

// GetVMTemplate retrieves a VM template
func (c *Client) GetVMTemplate(ctx context.Context, templateID string) (*VMTemplate, error) {
	var template VMTemplate
	if err := c.request(ctx, "GET", fmt.Sprintf("/api/templates/%s", templateID), nil, &template); err != nil {
		return nil, fmt.Errorf("failed to get template: %w", err)
	resp, err := c.httpClient.Do(req)
	if err != nil {
		return false, fmt.Errorf("novacron: %s %s: %w", method, path, err)
	}
	return &template, nil
}
	defer resp.Body.Close()

// ListVMTemplates lists VM templates
func (c *Client) ListVMTemplates(ctx context.Context) ([]*VMTemplate, error) {
	var templates []*VMTemplate
	if err := c.request(ctx, "GET", "/api/templates", nil, &templates); err != nil {
		return nil, fmt.Errorf("failed to list templates: %w", err)
	if resp.StatusCode < 200 || resp.StatusCode > 299 {
		return false, decodeError(resp)
	}
	return templates, nil
}

// UpdateVMTemplate updates a VM template
func (c *Client) UpdateVMTemplate(ctx context.Context, templateID string, template *VMTemplate) (*VMTemplate, error) {
	var result VMTemplate
	if err := c.request(ctx, "PUT", fmt.Sprintf("/api/templates/%s", templateID), template, &result); err != nil {
		return nil, fmt.Errorf("failed to update template: %w", err)
	if resp.StatusCode == http.StatusNoContent {
		return true, nil
	}
	return &result, nil
}

// DeleteVMTemplate deletes a VM template
func (c *Client) DeleteVMTemplate(ctx context.Context, templateID string) error {
	if err := c.request(ctx, "DELETE", fmt.Sprintf("/api/templates/%s", templateID), nil, nil); err != nil {
		return fmt.Errorf("failed to delete template: %w", err)
	if out == nil {
		_, _ = io.Copy(io.Discard, resp.Body)
		return false, nil
	}
	return nil
}

// Node Management

// ListNodes lists cluster nodes
func (c *Client) ListNodes(ctx context.Context) ([]*Node, error) {
	var nodes []*Node
	if err := c.request(ctx, "GET", "/api/nodes", nil, &nodes); err != nil {
		return nil, fmt.Errorf("failed to list nodes: %w", err)
	if err := json.NewDecoder(resp.Body).Decode(out); err != nil {
		return false, fmt.Errorf("novacron: decode %s %s answer: %w", method, path, err)
	}
	return nodes, nil
	return false, nil
}

// GetNode retrieves node information
func (c *Client) GetNode(ctx context.Context, nodeID string) (*Node, error) {
	var node Node
	if err := c.request(ctx, "GET", fmt.Sprintf("/api/nodes/%s", nodeID), nil, &node); err != nil {
		return nil, fmt.Errorf("failed to get node: %w", err)
func decodeError(resp *http.Response) error {
	data, _ := io.ReadAll(io.LimitReader(resp.Body, maxErrorBody))
	var body struct {
		Error   string `json:"error"`
		Message string `json:"message"`
	}
	return &node, nil
}

// GetNodeMetrics retrieves node metrics
func (c *Client) GetNodeMetrics(ctx context.Context, nodeID string, opts *MetricsOptions) (*NodeMetrics, error) {
	path := fmt.Sprintf("/api/nodes/%s/metrics", nodeID)
	if opts != nil {
		params := url.Values{}
		if !opts.StartTime.IsZero() {
			params.Set("start", opts.StartTime.Format(time.RFC3339))
		}
		if !opts.EndTime.IsZero() {
			params.Set("end", opts.EndTime.Format(time.RFC3339))
		}
		if len(params) > 0 {
			path += "?" + params.Encode()
	msg := strings.TrimSpace(string(data))
	if json.Unmarshal(data, &body) == nil {
		switch {
		case body.Error != "":
			msg = body.Error
		case body.Message != "":
			msg = body.Message
		}
	}

	var metrics NodeMetrics
	if err := c.request(ctx, "GET", path, nil, &metrics); err != nil {
		return nil, fmt.Errorf("failed to get node metrics: %w", err)
	}
	return &metrics, nil
}

// Health and Status

// HealthCheck performs a health check
func (c *Client) HealthCheck(ctx context.Context) (*HealthStatus, error) {
	var status HealthStatus
	if err := c.request(ctx, "GET", "/health", nil, &status); err != nil {
		return nil, fmt.Errorf("health check failed: %w", err)
	}
	return &status, nil
}

// GetVersion retrieves API version information
func (c *Client) GetVersion(ctx context.Context) (*Version, error) {
	var version Version
	if err := c.request(ctx, "GET", "/version", nil, &version); err != nil {
		return nil, fmt.Errorf("failed to get version: %w", err)
	}
	return &version, nil
	return &APIError{StatusCode: resp.StatusCode, Message: msg}
}

// Authentication

// Authenticate performs authentication and returns JWT token
func (c *Client) Authenticate(ctx context.Context, username, password string) (string, error) {
	authReq := map[string]string{
		"username": username,
		"password": password,
	}

	var authResp map[string]interface{}
	if err := c.request(ctx, "POST", "/api/auth/login", authReq, &authResp); err != nil {
		return "", fmt.Errorf("authentication failed: %w", err)
	}

	token, ok := authResp["token"].(string)
	if !ok {
		return "", fmt.Errorf("invalid token in response")
	}

	c.apiToken = token
	return token, nil
// escape path-escapes one identifier.
func escape(id string) string {
	return url.PathEscape(id)
}

// RefreshToken refreshes the JWT token
func (c *Client) RefreshToken(ctx context.Context) (string, error) {
	var authResp map[string]interface{}
	if err := c.request(ctx, "POST", "/api/auth/refresh", nil, &authResp); err != nil {
		return "", fmt.Errorf("token refresh failed: %w", err)
	}

	token, ok := authResp["token"].(string)
	if !ok {
		return "", fmt.Errorf("invalid token in response")
	}

	c.apiToken = token
	return token, nil
}