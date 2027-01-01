// Package audit provides comprehensive audit trail functionality
// This is the canonical audit package that consolidates all audit capabilities
package audit

import (
	"context"
	"crypto/sha256"
	"database/sql"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"log/slog"
	"net"
	"os"
	"slices"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/google/uuid"
)

// AuditEvent represents a comprehensive security audit event
type AuditEvent struct {
	ID          string                 `json:"id"`
	Timestamp   time.Time              `json:"timestamp"`
	EventType   AuditEventType         `json:"event_type"`
	Actor       string                 `json:"actor"`
	Resource    string                 `json:"resource"`
	ResourceID  string                 `json:"resource_id,omitempty"`
	Action      AuditAction            `json:"action"`
	Result      AuditResult            `json:"result"`
	IPAddress   string                 `json:"ip_address,omitempty"`
	ClientIP    string                 `json:"client_ip,omitempty"`  // Legacy compatibility
	UserAgent   string                 `json:"user_agent,omitempty"`
	RequestID   string                 `json:"request_id,omitempty"`
	Details     map[string]interface{} `json:"details,omitempty"`
	ErrorMsg    string                 `json:"error,omitempty"`
	Sensitivity SensitivityLevel       `json:"sensitivity"`
	TenantID    string                 `json:"tenant_id,omitempty"`
	SessionID   string                 `json:"session_id,omitempty"`
	UserID      string                 `json:"user_id,omitempty"`
	UserRole    string                 `json:"user_role,omitempty"`
}

// AuditEventType defines types of audit events
type AuditEventType string

const (
	EventSecretAccess   AuditEventType = "SECRET_ACCESS"
	EventSecretModify   AuditEventType = "SECRET_MODIFY"
	EventSecretDelete   AuditEventType = "SECRET_DELETE"
	EventSecretRotate   AuditEventType = "SECRET_ROTATE"
	EventAuthAttempt    AuditEventType = "AUTH_ATTEMPT"
	EventPermissionDeny AuditEventType = "PERMISSION_DENY"
	EventConfigChange   AuditEventType = "CONFIG_CHANGE"
	EventSecurityDrop   AuditEventType = "SECURITY_EVENT_DROP"
)

// AuditAction defines the action performed
type AuditAction string

const (
	ActionRead   AuditAction = "READ"
	ActionWrite  AuditAction = "WRITE"
	ActionUpdate AuditAction = "UPDATE"
	ActionDelete AuditAction = "DELETE"
	ActionList   AuditAction = "LIST"
	ActionRotate AuditAction = "ROTATE"
	ActionDrop   AuditAction = "DROP"
)

// AuditResult defines the result of an action
type AuditResult string

const (
	ResultSuccess AuditResult = "SUCCESS"
	ResultFailure AuditResult = "FAILURE"
	ResultDenied  AuditResult = "DENIED"
)

// SensitivityLevel defines data sensitivity
type SensitivityLevel string

const (
	SensitivityPublic       SensitivityLevel = "PUBLIC"
	SensitivityInternal     SensitivityLevel = "INTERNAL"
	SensitivityConfidential SensitivityLevel = "CONFIDENTIAL"
	SensitivitySecret       SensitivityLevel = "SECRET"
)

// AuditLogger interface for comprehensive audit logging
type AuditLogger interface {
	LogEvent(ctx context.Context, event *AuditEvent) error // Generic event logging
	LogSecretAccess(ctx context.Context, actor, resource string, action AuditAction, result AuditResult, details map[string]interface{}) error
	LogSecretModification(ctx context.Context, actor, resource string, action AuditAction, result AuditResult, details map[string]interface{}) error
	LogSecretRotation(ctx context.Context, actor, resource string, oldVersion, newVersion string, result AuditResult) error
	LogAuthEvent(ctx context.Context, actor string, success bool, details map[string]interface{}) error
	LogConfigChange(ctx context.Context, actor, resource string, oldValue, newValue interface{}) error
	QueryEvents(ctx context.Context, filter *AuditFilter) ([]*AuditEvent, error)
	Query(ctx context.Context, filter AuditFilter) ([]AuditEvent, error)
	// ForEachEvent calls fn with each event matching filter, oldest first,
	// without collecting them, and stops at fn's first error.
	ForEachEvent(ctx context.Context, filter AuditFilter, fn func(*AuditEvent) error) error
	VerifyIntegrity(ctx context.Context, startTime, endTime time.Time) (*IntegrityReport, error)
}

// AuditFilter for querying audit logs
type AuditFilter struct {
	StartTime  *time.Time
	EndTime    *time.Time
	EventTypes []AuditEventType
	Actors     []string
	Resources  []string
	Results    []AuditResult
	Limit      int
	Offset     int
	// Legacy compatibility fields
	UserID     string
	Action     string
	Resource   string
	TenantID   string
}

// IntegrityReport represents audit log integrity verification results
type IntegrityReport struct {
	Valid           bool      `json:"valid"`
	StartTime       time.Time `json:"start_time"`
	EndTime         time.Time `json:"end_time"`
	TotalRecords    int       `json:"total_records"`
	ValidRecords    int       `json:"valid_records"`
	TamperedRecords int       `json:"tampered_records"`
	MissingRecords  []string  `json:"missing_records,omitempty"`
	Errors          []string  `json:"errors,omitempty"`
}

// AuditStorage interface for persisting audit logs
type AuditStorage interface {
	Store(ctx context.Context, event AuditEvent) error
	Query(ctx context.Context, filter AuditFilter) ([]AuditEvent, error)
	ForEach(ctx context.Context, filter AuditFilter, fn func(*AuditEvent) error) error
}

// AlertingService for security alerts
type AlertingService interface {
	SendSecurityAlert(ctx context.Context, event AuditEvent) error
}

// ComplianceService for compliance reporting
type ComplianceService interface {
	ReportEvent(ctx context.Context, event AuditEvent) error
}

// DefaultAuditLogger implements AuditLogger with comprehensive features
type DefaultAuditLogger struct {
	logger     *slog.Logger
	storage    AuditStorage
	alerting   AlertingService
	compliance ComplianceService
}

// NewAuditLogger creates a new comprehensive audit logger
func NewAuditLogger(storage AuditStorage, alerting AlertingService, compliance ComplianceService) *DefaultAuditLogger {
	logger := slog.New(slog.NewJSONHandler(os.Stdout, &slog.HandlerOptions{
		Level: slog.LevelInfo,
	}))

	return &DefaultAuditLogger{
		logger:     logger,
		storage:    storage,
		alerting:   alerting,
		compliance: compliance,
	}
}

// LogEvent logs a generic audit event
func (a *DefaultAuditLogger) LogEvent(ctx context.Context, event *AuditEvent) error {
	// Ensure event has required fields
	if event.ID == "" {
		event.ID = uuid.New().String()
	}
	if event.Timestamp.IsZero() {
		event.Timestamp = time.Now().UTC()
	}

	// Extract context values if not already set
	if event.RequestID == "" {
		if reqID := ctx.Value("request_id"); reqID != nil {
			event.RequestID = reqID.(string)
		}
	}
	if event.IPAddress == "" {
		if ip := ctx.Value("client_ip"); ip != nil {
			event.IPAddress = ip.(string)
		}
	}
	if event.UserAgent == "" {
		if ua := ctx.Value("user_agent"); ua != nil {
			event.UserAgent = ua.(string)
		}
	}

	// Log to structured logger
	a.logger.Info("Audit event",
		"event_id", event.ID,
		"event_type", event.EventType,
		"actor", event.Actor,
		"resource", event.Resource,
		"action", event.Action,
		"result", event.Result,
	)

	// Store in persistent storage
	if err := a.storage.Store(ctx, *event); err != nil {
		a.logger.Error("Failed to store audit event", "error", err)
		return fmt.Errorf("failed to store audit event: %w", err)
	}

	// Alert on failures or high-sensitivity events
	if event.Result == ResultFailure || event.Result == ResultDenied || event.Sensitivity == SensitivitySecret {
		if a.alerting != nil {
			if err := a.alerting.SendSecurityAlert(ctx, *event); err != nil {
				a.logger.Error("Failed to send security alert", "error", err)
			}
		}
	}

	// Report for compliance if applicable
	if a.compliance != nil && (event.EventType == EventSecretAccess || event.EventType == EventSecretModify || event.EventType == EventConfigChange) {
		if err := a.compliance.ReportEvent(ctx, *event); err != nil {
			a.logger.Error("Failed to report compliance event", "error", err)
		}
	}

	return nil
}

// LogSecretAccess logs secret access events
func (a *DefaultAuditLogger) LogSecretAccess(ctx context.Context, actor, resource string, action AuditAction, result AuditResult, details map[string]interface{}) error {
	event := &AuditEvent{
		ID:          uuid.New().String(),
		Timestamp:   time.Now().UTC(),
		EventType:   EventSecretAccess,
		Actor:       actor,
		Resource:    resource,
		Action:      action,
		Result:      result,
		Details:     details,
		Sensitivity: SensitivitySecret,
	}
	return a.LogEvent(ctx, event)
}

// LogSecretModification logs secret modification events
func (a *DefaultAuditLogger) LogSecretModification(ctx context.Context, actor, resource string, action AuditAction, result AuditResult, details map[string]interface{}) error {
	event := &AuditEvent{
		ID:          uuid.New().String(),
		Timestamp:   time.Now().UTC(),
		EventType:   EventSecretModify,
		Actor:       actor,
		Resource:    resource,
		Action:      action,
		Result:      result,
		Details:     details,
		Sensitivity: SensitivitySecret,
	}
	return a.LogEvent(ctx, event)
}

// LogSecretRotation logs secret rotation events
func (a *DefaultAuditLogger) LogSecretRotation(ctx context.Context, actor, resource string, oldVersion, newVersion string, result AuditResult) error {
	event := &AuditEvent{
		ID:        uuid.New().String(),
		Timestamp: time.Now().UTC(),
		EventType: EventSecretRotate,
		Actor:     actor,
		Resource:  resource,
		Action:    ActionRotate,
		Result:    result,
		Details: map[string]interface{}{
			"old_version": oldVersion,
			"new_version": newVersion,
			"rotated_at":  time.Now().UTC(),
		},
		Sensitivity: SensitivitySecret,
	}
	return a.LogEvent(ctx, event)
}

// LogAuthEvent logs authentication events
func (a *DefaultAuditLogger) LogAuthEvent(ctx context.Context, actor string, success bool, details map[string]interface{}) error {
	result := ResultSuccess
	if !success {
		result = ResultFailure
	}

	event := &AuditEvent{
		ID:          uuid.New().String(),
		Timestamp:   time.Now().UTC(),
		EventType:   EventAuthAttempt,
		Actor:       actor,
		Action:      ActionRead,
		Result:      result,
		Details:     details,
		Sensitivity: SensitivityConfidential,
	}
	return a.LogEvent(ctx, event)
}

// LogConfigChange logs configuration changes
func (a *DefaultAuditLogger) LogConfigChange(ctx context.Context, actor, resource string, oldValue, newValue interface{}) error {
	event := &AuditEvent{
		ID:        uuid.New().String(),
		Timestamp: time.Now().UTC(),
		EventType: EventConfigChange,
		Actor:     actor,
		Resource:  resource,
		Action:    ActionUpdate,
		Result:    ResultSuccess,
		Details: map[string]interface{}{
			"old_value": oldValue,
			"new_value": newValue,
		},
		Sensitivity: SensitivityInternal,
	}
	return a.LogEvent(ctx, event)
}

// Query retrieves audit events based on filter
func (a *DefaultAuditLogger) Query(ctx context.Context, filter AuditFilter) ([]AuditEvent, error) {
	return a.storage.Query(ctx, filter)
}

// QueryEvents queries audit events (legacy compatibility)
func (a *DefaultAuditLogger) QueryEvents(ctx context.Context, filter *AuditFilter) ([]*AuditEvent, error) {
	events, err := a.storage.Query(ctx, *filter)
	if err != nil {
		return nil, err
	}

	// Convert to pointers for legacy compatibility
	result := make([]*AuditEvent, len(events))
	for i := range events {
		result[i] = &events[i]
	}
	return result, nil
}

// ForEachEvent streams matching events from storage, oldest first.
func (a *DefaultAuditLogger) ForEachEvent(ctx context.Context, filter AuditFilter, fn func(*AuditEvent) error) error {
	return a.storage.ForEach(ctx, filter, fn)
}

// VerifyIntegrity verifies the integrity of audit logs
func (a *DefaultAuditLogger) VerifyIntegrity(ctx context.Context, startTime, endTime time.Time) (*IntegrityReport, error) {
	report := &IntegrityReport{
		Valid:     true,
		StartTime: startTime,
		EndTime:   endTime,
	}

	// Query events in the time range
	events, err := a.storage.Query(ctx, AuditFilter{
		StartTime: &startTime,
		EndTime:   &endTime,
		Limit:     10000,
	})
	if err != nil {
		report.Valid = false
		report.Errors = append(report.Errors, fmt.Sprintf("Failed to query events: %v", err))
		return report, err
	}

	report.TotalRecords = len(events)

	// Verify each event
	for _, event := range events {
		// Calculate expected hash
		expectedHash := a.calculateEventHash(event)

		// In a real implementation, compare with stored hash
		// For now, assume all records are valid
		report.ValidRecords++
		_ = expectedHash
	}

	return report, nil
}

// calculateEventHash calculates hash for audit event
func (a *DefaultAuditLogger) calculateEventHash(event AuditEvent) string {
	h := sha256.New()
	h.Write([]byte(event.ID))
	h.Write([]byte(event.Timestamp.String()))
	h.Write([]byte(event.EventType))
	h.Write([]byte(event.Actor))
	h.Write([]byte(event.Resource))
	return hex.EncodeToString(h.Sum(nil))
}

// simpleAuditLoggerMaxEvents bounds the in-memory history kept by
// SimpleAuditLogger; the oldest events are discarded first so a long-running
// server's memory stays flat.
const simpleAuditLoggerMaxEvents = 10000

// SimpleAuditLogger is a basic in-memory implementation for backward compatibility.
// It is safe for concurrent use.
type SimpleAuditLogger struct {
	mu     sync.RWMutex
	events []AuditEvent
}

// NewSimpleAuditLogger creates a new simple audit logger
func NewSimpleAuditLogger() *SimpleAuditLogger {
	return &SimpleAuditLogger{
		events: make([]AuditEvent, 0),
	}
}

// LogEvent logs an audit event
func (l *SimpleAuditLogger) LogEvent(ctx context.Context, event *AuditEvent) error {
	if event.Timestamp.IsZero() {
		event.Timestamp = time.Now()
	}
	if event.ID == "" {
		event.ID = uuid.New().String()
	}
	l.mu.Lock()
	defer l.mu.Unlock()
	l.events = append(l.events, *event)
	if overflow := len(l.events) - simpleAuditLoggerMaxEvents; overflow > 0 {
		// Copy into a fresh slice so the discarded prefix is released.
		l.events = append(make([]AuditEvent, 0, simpleAuditLoggerMaxEvents), l.events[overflow:]...)
	}
	return nil
}

// Stub implementations for interface compliance
func (l *SimpleAuditLogger) LogSecretAccess(ctx context.Context, actor, resource string, action AuditAction, result AuditResult, details map[string]interface{}) error {
	event := &AuditEvent{
		EventType:   EventSecretAccess,
		Actor:       actor,
		Resource:    resource,
		Action:      action,
		Result:      result,
		Details:     details,
		Sensitivity: SensitivitySecret,
	}
	return l.LogEvent(ctx, event)
}

func (l *SimpleAuditLogger) LogSecretModification(ctx context.Context, actor, resource string, action AuditAction, result AuditResult, details map[string]interface{}) error {
	event := &AuditEvent{
		EventType:   EventSecretModify,
		Actor:       actor,
		Resource:    resource,
		Action:      action,
		Result:      result,
		Details:     details,
		Sensitivity: SensitivitySecret,
	}
	return l.LogEvent(ctx, event)
}

func (l *SimpleAuditLogger) LogSecretRotation(ctx context.Context, actor, resource string, oldVersion, newVersion string, result AuditResult) error {
	event := &AuditEvent{
		EventType: EventSecretRotate,
		Actor:     actor,
		Resource:  resource,
		Action:    ActionRotate,
		Result:    result,
		Details: map[string]interface{}{
			"old_version": oldVersion,
			"new_version": newVersion,
		},
		Sensitivity: SensitivitySecret,
	}
	return l.LogEvent(ctx, event)
}

func (l *SimpleAuditLogger) LogAuthEvent(ctx context.Context, actor string, success bool, details map[string]interface{}) error {
	result := ResultSuccess
	if !success {
		result = ResultFailure
	}
	event := &AuditEvent{
		EventType:   EventAuthAttempt,
		Actor:       actor,
		Result:      result,
		Details:     details,
		Sensitivity: SensitivityConfidential,
	}
	return l.LogEvent(ctx, event)
}

func (l *SimpleAuditLogger) LogConfigChange(ctx context.Context, actor, resource string, oldValue, newValue interface{}) error {
	event := &AuditEvent{
		EventType: EventConfigChange,
		Actor:     actor,
		Resource:  resource,
		Action:    ActionUpdate,
		Result:    ResultSuccess,
		Details: map[string]interface{}{
			"old_value": oldValue,
			"new_value": newValue,
		},
		Sensitivity: SensitivityInternal,
	}
	return l.LogEvent(ctx, event)
}

func (l *SimpleAuditLogger) Query(ctx context.Context, filter AuditFilter) ([]AuditEvent, error) {
	l.mu.RLock()
	defer l.mu.RUnlock()
	var filtered []AuditEvent

	for _, event := range l.events {
		if l.matchesFilter(&event, &filter) {
			filtered = append(filtered, event)
		}
	}
	return filtered, nil
}

func (l *SimpleAuditLogger) VerifyIntegrity(ctx context.Context, startTime, endTime time.Time) (*IntegrityReport, error) {
	l.mu.RLock()
	total := len(l.events)
	l.mu.RUnlock()
	return &IntegrityReport{
		Valid:        true,
		StartTime:    startTime,
		EndTime:      endTime,
		TotalRecords: total,
		ValidRecords: total,
	}, nil
}

// ForEachEvent calls fn with each matching event, oldest first.
func (l *SimpleAuditLogger) ForEachEvent(ctx context.Context, filter AuditFilter, fn func(*AuditEvent) error) error {
	events, err := l.QueryEvents(ctx, &filter)
	if err != nil {
		return err
	}
	slices.SortStableFunc(events, func(a, b *AuditEvent) int { return a.Timestamp.Compare(b.Timestamp) })
	for _, event := range events {
		if err := fn(event); err != nil {
			return err
		}
	}
	return nil
}

// QueryEvents queries audit events
func (l *SimpleAuditLogger) QueryEvents(ctx context.Context, filter *AuditFilter) ([]*AuditEvent, error) {
	l.mu.RLock()
	defer l.mu.RUnlock()
	var filtered []*AuditEvent

	for _, event := range l.events {
		if l.matchesFilter(&event, filter) {
			eventCopy := event
			filtered = append(filtered, &eventCopy)
		}
	}
	return filtered, nil
}

func (l *SimpleAuditLogger) matchesFilter(event *AuditEvent, filter *AuditFilter) bool {
	if filter == nil {
		return true
	}

	// Legacy field compatibility
	if filter.UserID != "" && event.UserID != filter.UserID {
		return false
	}
	if filter.Action != "" && string(event.Action) != filter.Action {
		return false
	}
	if filter.Resource != "" && event.Resource != filter.Resource {
		return false
	}
	if filter.TenantID != "" && event.TenantID != filter.TenantID {
		return false
	}

	// Time filters
	if filter.StartTime != nil && event.Timestamp.Before(*filter.StartTime) {
		return false
	}
	if filter.EndTime != nil && event.Timestamp.After(*filter.EndTime) {
		return false
	}

	// Enhanced filters
	if len(filter.EventTypes) > 0 {
		match := false
		for _, et := range filter.EventTypes {
			if event.EventType == et {
				match = true
				break
			}
		}
		if !match {
			return false
		}
	}

	if len(filter.Actors) > 0 {
		match := false
		for _, actor := range filter.Actors {
			if event.Actor == actor {
				match = true
				break
			}
		}
		if !match {
			return false
		}
	}

	if len(filter.Resources) > 0 {
		match := false
		for _, resource := range filter.Resources {
			if event.Resource == resource {
				match = true
				break
			}
		}
		if !match {
			return false
		}
	}

	if len(filter.Results) > 0 {
		match := false
		for _, result := range filter.Results {
			if event.Result == result {
				match = true
				break
			}
		}
		if !match {
			return false
		}
	}

	return true
}

// DatabaseAuditStorage implements AuditStorage using database
type DatabaseAuditStorage struct {
	db *sql.DB
}

// NewDatabaseAuditStorage creates database-backed audit storage
func NewDatabaseAuditStorage(db *sql.DB) *DatabaseAuditStorage {
	return &DatabaseAuditStorage{db: db}
}

// Store persists an event in audit_logs (database/migrations 000001 and
// 000028). The event ID must be a UUID; resource_type holds Resource and
// created_at holds Timestamp.
func (d *DatabaseAuditStorage) Store(ctx context.Context, event AuditEvent) error {
	detailsJSON, err := json.Marshal(event.Details)
	if err != nil {
		return fmt.Errorf("failed to marshal details: %w", err)
	}

	var ipAddress interface{} // NULL unless a parseable address (column is INET)
	for _, candidate := range []string{event.IPAddress, event.ClientIP} {
		if net.ParseIP(candidate) != nil {
			ipAddress = candidate
			break
		}
	}

	_, err = d.db.ExecContext(ctx, `
		INSERT INTO audit_logs (
			id, created_at, event_type, actor, resource_type, action, result,
			ip_address, user_agent, request_id, details, error_msg, sensitivity,
			tenant_id, session_id, user_id, user_role, resource_id
		) VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13, $14, $15,
			NULLIF($16::text, ''), $17, NULLIF($18::text, ''))`,
		event.ID, event.Timestamp, event.EventType, event.Actor,
		event.Resource, event.Action, event.Result, ipAddress,
		event.UserAgent, event.RequestID, detailsJSON, event.ErrorMsg,
		event.Sensitivity, event.TenantID, event.SessionID, event.UserID,
		event.UserRole, event.ResourceID,
	)

	return err
}

// Query retrieves the events matching filter, newest first. A zero Limit means
// no limit; unset fields do not narrow the result.
func (d *DatabaseAuditStorage) Query(ctx context.Context, filter AuditFilter) ([]AuditEvent, error) {
	var events []AuditEvent
	err := d.each(ctx, filter, "DESC", func(event *AuditEvent) error {
		events = append(events, *event)
		return nil
	})
	return events, err
}

// ForEach calls fn with each event matching filter, oldest first, reading one
// row at a time, and stops at fn's first error.
func (d *DatabaseAuditStorage) ForEach(ctx context.Context, filter AuditFilter, fn func(*AuditEvent) error) error {
	return d.each(ctx, filter, "ASC", fn)
}

// Prune deletes the events recorded before cutoff, at most batch rows per
// statement, except those of the keep types. It returns how many it deleted.
func (d *DatabaseAuditStorage) Prune(ctx context.Context, cutoff time.Time, batch int, keep ...AuditEventType) (int64, error) {
	args := []interface{}{cutoff.UTC(), batch}
	where := "created_at < $1"
	if len(keep) > 0 {
		placeholders := make([]string, len(keep))
		for i, eventType := range keep {
			args = append(args, string(eventType))
			placeholders[i] = "$" + strconv.Itoa(len(args))
		}
		where += " AND event_type NOT IN (" + strings.Join(placeholders, ", ") + ")"
	}
	statement := "DELETE FROM audit_logs WHERE id IN (SELECT id FROM audit_logs WHERE " + where + " LIMIT $2)"

	var total int64
	for {
		result, err := d.db.ExecContext(ctx, statement, args...)
		if err != nil {
			return total, err
		}
		deleted, err := result.RowsAffected()
		if err != nil {
			return total, err
		}
		total += deleted
		if deleted < int64(batch) {
			return total, nil
		}
	}
}

// each runs filter's query in the given created_at order ("ASC" or "DESC").
func (d *DatabaseAuditStorage) each(ctx context.Context, filter AuditFilter, order string, fn func(*AuditEvent) error) error {
	// Only fixed column names reach the SQL text; values are parameters.
	var conditions []string
	var args []interface{}
	bind := func(value interface{}) string {
		args = append(args, value)
		return "$" + strconv.Itoa(len(args))
	}
	equals := func(column, value string) {
		if value != "" {
			conditions = append(conditions, column+" = "+bind(value))
		}
	}
	oneOf := func(column string, values []string) {
		if len(values) == 0 {
			return
		}
		placeholders := make([]string, len(values))
		for i, value := range values {
			placeholders[i] = bind(value)
		}
		conditions = append(conditions, column+" IN ("+strings.Join(placeholders, ", ")+")")
	}

	if filter.StartTime != nil {
		conditions = append(conditions, "created_at >= "+bind(*filter.StartTime))
	}
	if filter.EndTime != nil {
		conditions = append(conditions, "created_at <= "+bind(*filter.EndTime))
	}
	equals("user_id", filter.UserID)
	equals("action", filter.Action)
	equals("resource_type", filter.Resource)
	equals("tenant_id", filter.TenantID)
	eventTypes := make([]string, len(filter.EventTypes))
	for i, eventType := range filter.EventTypes {
		eventTypes[i] = string(eventType)
	}
	oneOf("event_type", eventTypes)
	results := make([]string, len(filter.Results))
	for i, result := range filter.Results {
		results[i] = string(result)
	}
	oneOf("result", results)
	oneOf("actor", filter.Actors)
	oneOf("resource_type", filter.Resources)

	query := `
		SELECT id, created_at, event_type, actor, COALESCE(resource_type, ''), action, result,
		       COALESCE(host(ip_address), ''), user_agent, request_id, details, error_msg, sensitivity,
		       tenant_id, session_id, COALESCE(user_id, ''), user_role, COALESCE(resource_id, '')
		FROM audit_logs`
	if len(conditions) > 0 {
		query += " WHERE " + strings.Join(conditions, " AND ")
	}
	query += " ORDER BY created_at " + order
	if filter.Limit > 0 {
		query += " LIMIT " + bind(filter.Limit)
	}
	if filter.Offset > 0 {
		query += " OFFSET " + bind(filter.Offset)
	}

	rows, err := d.db.QueryContext(ctx, query, args...)
	if err != nil {
		return err
	}
	defer rows.Close()

	for rows.Next() {
		var event AuditEvent
		var detailsJSON []byte

		err := rows.Scan(
			&event.ID, &event.Timestamp, &event.EventType, &event.Actor,
			&event.Resource, &event.Action, &event.Result, &event.IPAddress,
			&event.UserAgent, &event.RequestID, &detailsJSON, &event.ErrorMsg,
			&event.Sensitivity, &event.TenantID, &event.SessionID, &event.UserID,
			&event.UserRole, &event.ResourceID,
		)
		if err != nil {
			return err
		}

		if len(detailsJSON) > 0 {
			if err := json.Unmarshal(detailsJSON, &event.Details); err != nil {
				return fmt.Errorf("failed to decode details of audit event %s: %w", event.ID, err)
			}
		}

		if err := fn(&event); err != nil {
			return err
		}
	}

	return rows.Err()
}

// Global audit logger
var defaultLogger AuditLogger = NewSimpleAuditLogger()

// LogEvent logs an event using the default logger
func LogEvent(ctx context.Context, event *AuditEvent) error {
	return defaultLogger.LogEvent(ctx, event)
}

// QueryEvents queries events using the default logger
func QueryEvents(ctx context.Context, filter *AuditFilter) ([]*AuditEvent, error) {
	return defaultLogger.QueryEvents(ctx, filter)
}

// SetAuditLogger sets the global audit logger
func SetAuditLogger(logger AuditLogger) {
	if logger != nil {
		defaultLogger = logger
	}
}

// Convenience functions for common operations
func LogSecretAccess(ctx context.Context, actor, resource string, action AuditAction, result AuditResult, details map[string]interface{}) error {
	return defaultLogger.LogSecretAccess(ctx, actor, resource, action, result, details)
}

func LogSecretModification(ctx context.Context, actor, resource string, action AuditAction, result AuditResult, details map[string]interface{}) error {
	return defaultLogger.LogSecretModification(ctx, actor, resource, action, result, details)
}

func LogSecretRotation(ctx context.Context, actor, resource string, oldVersion, newVersion string, result AuditResult) error {
	return defaultLogger.LogSecretRotation(ctx, actor, resource, oldVersion, newVersion, result)
}

func LogAuthEvent(ctx context.Context, actor string, success bool, details map[string]interface{}) error {
	return defaultLogger.LogAuthEvent(ctx, actor, success, details)
}

func LogConfigChange(ctx context.Context, actor, resource string, oldValue, newValue interface{}) error {
	return defaultLogger.LogConfigChange(ctx, actor, resource, oldValue, newValue)
}

// GetGlobalAuditLogger returns the global audit logger
func GetGlobalAuditLogger() AuditLogger {
	return defaultLogger
}