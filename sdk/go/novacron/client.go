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

// TrustedOperatorHeader is the opt-in marker the fabric job submit route
// requires: the job runs as a native process on a fabric node. It states
// intent only; the server still checks the caller's role.
const TrustedOperatorHeader = "X-NovaCron-Trusted-Operator"

// maxErrorBody bounds how much of an error answer is read.
const maxErrorBody = 64 << 10

// defaultTimeout bounds a request whose context has no deadline.
const defaultTimeout = 30 * time.Second

// Client talks to one api-server. It is safe for concurrent use.
type Client struct {
	baseURL    string
	httpClient *http.Client

	mu           sync.RWMutex
	token        string
	refreshToken string
	expiresAt    time.Time
}

// Option configures a Client.
type Option func(*Client)

// WithHTTPClient replaces the default HTTP client. A Timeout set on it bounds
// every request, whatever the request's context allows.
func WithHTTPClient(hc *http.Client) Option {
	return func(c *Client) { c.httpClient = hc }
}

// WithToken starts the client with an existing access token.
func WithToken(token string) Option {
	return func(c *Client) { c.token = token }
}

// NewClient returns a client for an http:// or https:// server URL. Each
// request is bounded by its context's deadline, or by 30 s without one: give
// calls that create, migrate or restore a VM a deadline of a few minutes.
func NewClient(serverURL string, opts ...Option) (*Client, error) {
	u, err := url.Parse(serverURL)
	if err != nil {
		return nil, fmt.Errorf("novacron: invalid server URL %q: %w", serverURL, err)
	}
	if (u.Scheme != "http" && u.Scheme != "https") || u.Host == "" {
		return nil, fmt.Errorf("novacron: invalid server URL %q: want http://host:port or https://host:port", serverURL)
	}
	c := &Client{
		baseURL:    strings.TrimRight(serverURL, "/"),
		httpClient: &http.Client{},
	}
	for _, opt := range opts {
		opt(c)
	}
	return c, nil
}

// Token returns the current access token ("" before Login).
func (c *Client) Token() string {
	c.mu.RLock()
	defer c.mu.RUnlock()
	return c.token
}

// SetToken replaces the access token, for example one stored by a previous
// process.
func (c *Client) SetToken(token string) {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.token = token
}

// APIError is a non-2xx answer.
type APIError struct {
	StatusCode int
	// Message is the server's reason ({"error":"..."} or {"message":"..."}),
	// or the raw body when it carried neither.
	Message string
}

func (e *APIError) Error() string {
	if e.Message == "" {
		return fmt.Sprintf("novacron: HTTP %d %s", e.StatusCode, http.StatusText(e.StatusCode))
	}
	return fmt.Sprintf("novacron: HTTP %d: %s", e.StatusCode, e.Message)
}

// IsNotFound reports whether err is a 404 answer. The server also answers 404
// for resources outside the caller's organization.
func IsNotFound(err error) bool {
	var apiErr *APIError
	return errors.As(err, &apiErr) && apiErr.StatusCode == http.StatusNotFound
}

// do sends one request and decodes a JSON answer into out (when non-nil and
// the answer has a body). It reports whether the answer was 204 No Content.
func (c *Client) do(ctx context.Context, method, path string, query url.Values, body, out interface{}, header http.Header) (noContent bool, err error) {
	if _, ok := ctx.Deadline(); !ok {
		var cancel context.CancelFunc
		ctx, cancel = context.WithTimeout(ctx, defaultTimeout)
		defer cancel()
	}

	reqURL := c.baseURL + path
	if len(query) > 0 {
		reqURL += "?" + query.Encode()
	}

	var reader io.Reader
	if body != nil {
		data, err := json.Marshal(body)
		if err != nil {
			return false, fmt.Errorf("novacron: encode request: %w", err)
		}
		reader = bytes.NewReader(data)
	}

	req, err := http.NewRequestWithContext(ctx, method, reqURL, reader)
	if err != nil {
		return false, fmt.Errorf("novacron: %w", err)
	}
	req.Header.Set("Accept", "application/json")
	if body != nil {
		req.Header.Set("Content-Type", "application/json")
	}
	for k, vs := range header {
		for _, v := range vs {
			req.Header.Add(k, v)
		}
	}
	if token := c.Token(); token != "" {
		req.Header.Set("Authorization", "Bearer "+token)
	}

	resp, err := c.httpClient.Do(req)
	if err != nil {
		return false, fmt.Errorf("novacron: %s %s: %w", method, path, err)
	}
	defer resp.Body.Close()

	if resp.StatusCode < 200 || resp.StatusCode > 299 {
		return false, decodeError(resp)
	}
	if resp.StatusCode == http.StatusNoContent {
		return true, nil
	}
	if out == nil {
		_, _ = io.Copy(io.Discard, resp.Body)
		return false, nil
	}
	if err := json.NewDecoder(resp.Body).Decode(out); err != nil {
		return false, fmt.Errorf("novacron: decode %s %s answer: %w", method, path, err)
	}
	return false, nil
}

func decodeError(resp *http.Response) error {
	data, _ := io.ReadAll(io.LimitReader(resp.Body, maxErrorBody))
	var body struct {
		Error   string `json:"error"`
		Message string `json:"message"`
	}
	msg := strings.TrimSpace(string(data))
	if json.Unmarshal(data, &body) == nil {
		switch {
		case body.Error != "":
			msg = body.Error
		case body.Message != "":
			msg = body.Message
		}
	}
	return &APIError{StatusCode: resp.StatusCode, Message: msg}
}

// escape path-escapes one identifier.
func escape(id string) string {
	return url.PathEscape(id)
}
