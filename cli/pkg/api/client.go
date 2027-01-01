package api

import (
	"bytes"
	"context"
	"crypto/tls"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"strings"
	"time"
)

// TrustedOperatorHeader is the opt-in marker the fabric job / work-unit
// submit routes require. Those routes run the workload as a native process on
// a fabric node (sandboxed only where the node enables bubblewrap), so a client
// must state that it intends that by sending this header. It is an intent
// marker, not an authorization control: the server still checks the caller's
// admin role.
const TrustedOperatorHeader = "X-NovaCron-Trusted-Operator"

// Client is the main API client
type Client struct {
	baseURL    string
	httpClient *http.Client
	token      string
}

// NewClient creates a new API client for an http or https server URL.
func NewClient(baseURL string, options ...Option) (*Client, error) {
	u, err := url.Parse(baseURL)
	if err != nil {
		return nil, fmt.Errorf("invalid server URL %q: %w", baseURL, err)
	}
	if (u.Scheme != "http" && u.Scheme != "https") || u.Host == "" {
		return nil, fmt.Errorf("invalid server URL %q: want http://host:port or https://host:port", baseURL)
	}

	// No client-wide Timeout: it would cut calls whose context allows longer
	// (migrate, order, restore). Callers bound each request with its context.
	client := &Client{
		baseURL: strings.TrimRight(baseURL, "/"),
		httpClient: &http.Client{
			Transport: &http.Transport{
				Proxy:           http.ProxyFromEnvironment,
				TLSClientConfig: &tls.Config{MinVersion: tls.VersionTLS12},
			},
		},
	}

	for _, opt := range options {
		opt(client)
	}

	return client, nil
}

// Option is a client configuration option
type Option func(*Client)

// WithHTTPClient sets a custom HTTP client
func WithHTTPClient(httpClient *http.Client) Option {
	return func(c *Client) {
		c.httpClient = httpClient
	}
}

// WithInsecure disables TLS certificate verification
func WithInsecure(insecure bool) Option {
	return func(c *Client) {
		if transport, ok := c.httpClient.Transport.(*http.Transport); ok {
			transport.TLSClientConfig.InsecureSkipVerify = insecure // #nosec G402 -- opt-in per cluster (--insecure)
		}
	}
}

// WithTimeout sets the HTTP client timeout
func WithTimeout(timeout time.Duration) Option {
	return func(c *Client) {
		c.httpClient.Timeout = timeout
	}
}

// BaseURL returns the server URL the client talks to.
func (c *Client) BaseURL() string {
	return c.baseURL
}

// SetToken sets the bearer token sent with every request
func (c *Client) SetToken(token string) {
	c.token = token
}

// Request makes an HTTP request
func (c *Client) Request(ctx context.Context, method, path string, body interface{}) (*http.Response, error) {
	return c.RequestWithHeaders(ctx, method, path, body, nil)
}

// RequestWithHeaders makes an HTTP request with extra headers. Headers are
// set before the request is sent, so they reach the server. This is the
// extension point for routes that require an opt-in marker (for example the
// trusted-operator header on the fabric job / work-unit submit routes).
func (c *Client) RequestWithHeaders(ctx context.Context, method, path string, body interface{}, headers map[string]string) (*http.Response, error) {
	// Build the request URL
	reqURL := c.baseURL + path

	// Encode body if present
	var bodyReader io.Reader
	if body != nil {
		data, err := json.Marshal(body)
		if err != nil {
			return nil, fmt.Errorf("failed to marshal request body: %w", err)
		}
		bodyReader = bytes.NewReader(data)
	}

	// Create request
	req, err := http.NewRequestWithContext(ctx, method, reqURL, bodyReader)
	if err != nil {
		return nil, fmt.Errorf("failed to create request: %w", err)
	}

	// Set headers
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Accept", "application/json")
	for name, value := range headers {
		req.Header.Set(name, value)
	}

	// Add authentication
	if c.token != "" {
		req.Header.Set("Authorization", "Bearer "+c.token)
	}

	// Send request
	resp, err := c.httpClient.Do(req)
	if err != nil {
		return nil, fmt.Errorf("cannot reach %s: %w", c.baseURL, unwrapURLError(err))
	}

	// Check for errors
	if resp.StatusCode >= 400 {
		defer resp.Body.Close()
		return nil, errorFromResponse(resp)
	}

	return resp, nil
}

// errorFromResponse turns a non-2xx response into an error. The API reports most
// failures as {"error":"..."} while the DWCP handlers use {"code","message",...};
// both are accepted, and an unrecognized body is surfaced verbatim rather than
// reduced to a bare status code.
func errorFromResponse(resp *http.Response) error {
	body, err := io.ReadAll(io.LimitReader(resp.Body, 64<<10))
	if err != nil {
		return fmt.Errorf("request failed with status %d", resp.StatusCode)
	}

	var apiErr ErrorResponse
	apiErr.StatusCode = resp.StatusCode
	if err := json.Unmarshal(body, &apiErr); err == nil && apiErr.message() != "" {
		return &apiErr
	}

	if msg := strings.TrimSpace(string(body)); msg != "" {
		return fmt.Errorf("request failed with status %d: %s", resp.StatusCode, msg)
	}

	return statusError(resp.StatusCode)
}

// statusError describes a failure whose response carried no message.
func statusError(status int) error {
	if text := http.StatusText(status); text != "" {
		return fmt.Errorf("request failed with status %d (%s)", status, text)
	}
	return fmt.Errorf("request failed with status %d", status)
}

// Get makes a GET request
func (c *Client) Get(ctx context.Context, path string, result interface{}) error {
	resp, err := c.Request(ctx, http.MethodGet, path, nil)
	if err != nil {
		return err
	}
	defer resp.Body.Close()

	if result != nil {
		if err := json.NewDecoder(resp.Body).Decode(result); err != nil {
			return fmt.Errorf("failed to decode response: %w", err)
		}
	}

	return nil
}

// Post makes a POST request
func (c *Client) Post(ctx context.Context, path string, body, result interface{}) error {
	resp, err := c.Request(ctx, http.MethodPost, path, body)
	if err != nil {
		return err
	}
	defer resp.Body.Close()

	if result != nil {
		if err := json.NewDecoder(resp.Body).Decode(result); err != nil {
			return fmt.Errorf("failed to decode response: %w", err)
		}
	}

	return nil
}

// PostWithHeaders makes a POST request with extra headers (see
// RequestWithHeaders).
func (c *Client) PostWithHeaders(ctx context.Context, path string, body, result interface{}, headers map[string]string) error {
	resp, err := c.RequestWithHeaders(ctx, http.MethodPost, path, body, headers)
	if err != nil {
		return err
	}
	defer resp.Body.Close()

	if result != nil {
		if err := json.NewDecoder(resp.Body).Decode(result); err != nil {
			return fmt.Errorf("failed to decode response: %w", err)
		}
	}

	return nil
}

// Put makes a PUT request
func (c *Client) Put(ctx context.Context, path string, body, result interface{}) error {
	resp, err := c.Request(ctx, http.MethodPut, path, body)
	if err != nil {
		return err
	}
	defer resp.Body.Close()

	if result != nil {
		if err := json.NewDecoder(resp.Body).Decode(result); err != nil {
			return fmt.Errorf("failed to decode response: %w", err)
		}
	}

	return nil
}

// Delete makes a DELETE request
func (c *Client) Delete(ctx context.Context, path string) error {
	resp, err := c.Request(ctx, http.MethodDelete, path, nil)
	if err != nil {
		return err
	}
	defer resp.Body.Close()

	return nil
}

// unwrapURLError drops net/url's "Get \"<url>\":" prefix; the caller already
// names the server.
func unwrapURLError(err error) error {
	var urlErr *url.Error
	if errors.As(err, &urlErr) {
		return urlErr.Err
	}
	return err
}

// ErrorResponse represents an API error
type ErrorResponse struct {
	Code    string `json:"code"`
	Message string `json:"message"`
	Details string `json:"details,omitempty"`
	// ErrorText carries the {"error":"..."} shape used by the API's JSON error
	// helper (the fabric and cluster handlers).
	ErrorText string `json:"error,omitempty"`
	// StatusCode is the HTTP status the error was returned with.
	StatusCode int `json:"-"`
}

// message returns the error detail from whichever shape the server used.
func (e *ErrorResponse) message() string {
	if e.Message != "" {
		return e.Message
	}
	return e.ErrorText
}

// Error implements the error interface
func (e *ErrorResponse) Error() string {
	msg := e.message()
	if msg == "" {
		return statusError(e.StatusCode).Error()
	}

	if e.Code == "" {
		return msg
	}
	if e.Details != "" {
		return fmt.Sprintf("%s: %s (%s)", e.Code, msg, e.Details)
	}
	return fmt.Sprintf("%s: %s", e.Code, msg)
}
