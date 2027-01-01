package handlers

import (
	"cmp"
	"context"
	"database/sql"
	"encoding/csv"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log"
	"net/http"
	"slices"
	"strconv"
	"strings"
	"time"

	"github.com/google/uuid"
	"github.com/gorilla/mux"
	"github.com/gorilla/websocket"
	"github.com/khryptorgraphics/novacron/backend/core/audit"
	"github.com/khryptorgraphics/novacron/backend/core/auth"
)

// SecurityHandlers provides HTTP handlers for security endpoints
type SecurityHandlers struct {
	twoFactorService *auth.TwoFactorService
	auditLogger      audit.AuditLogger
	rbacStore        UserRoleStore
	scans            scanStore
}

type scanRecord struct {
	ScanID      string       `json:"scan_id"`
	Status      string       `json:"status"`
	Targets     []string     `json:"targets"`
	ScanTypes   []ScanType   `json:"scan_types"`
	StartedAt   time.Time    `json:"started_at"`
	CompletedAt *time.Time   `json:"completed_at,omitempty"`
	Error       string       `json:"error,omitempty"`
	Results     *ScanResults `json:"results,omitempty"`
}

// NewSecurityHandlers creates new security handlers
func NewSecurityHandlers(twoFactorService *auth.TwoFactorService, deps ...interface{}) *SecurityHandlers {
	handler := &SecurityHandlers{
		twoFactorService: twoFactorService,
		auditLogger:      audit.NewSimpleAuditLogger(),
		scans:            newMemoryScanStore(),
	}

	for _, dependency := range deps {
		switch typed := dependency.(type) {
		case audit.AuditLogger:
			handler.auditLogger = typed
		case UserRoleStore:
			handler.rbacStore = typed
		}
	}

	return handler
}

func (h *SecurityHandlers) WithRBACStore(store UserRoleStore) *SecurityHandlers {
	h.rbacStore = store
	return h
}

// RegisterRoutes registers all security routes
func (h *SecurityHandlers) RegisterRoutes(router *mux.Router) {
	// 2FA routes
	router.HandleFunc("/api/auth/2fa/setup", h.Setup2FA).Methods("POST")
	router.HandleFunc("/api/auth/2fa/qr", h.GenerateQRCode).Methods("GET")
	router.HandleFunc("/api/auth/2fa/verify", h.Verify2FA).Methods("POST")
	router.HandleFunc("/api/auth/2fa/enable", h.Enable2FA).Methods("POST")
	router.HandleFunc("/api/auth/2fa/disable", h.Disable2FA).Methods("POST")
	router.HandleFunc("/api/auth/2fa/backup-codes", h.GetBackupCodes).Methods("GET")
	router.HandleFunc("/api/auth/2fa/backup-codes", h.RegenerateBackupCodes).Methods("POST")
	router.HandleFunc("/api/auth/2fa/status", h.Get2FAStatus).Methods("GET")

	// Security monitoring routes
	router.HandleFunc("/api/security/threats", h.GetThreats).Methods("GET")
	router.HandleFunc("/api/security/vulnerabilities", h.GetVulnerabilities).Methods("GET")
	router.HandleFunc("/api/security/compliance", h.GetComplianceStatus).Methods("GET")
	router.HandleFunc("/api/security/incidents", h.GetIncidents).Methods("GET")
	router.HandleFunc("/api/security/events", h.GetSecurityEvents).Methods("GET")
	router.HandleFunc("/api/security/scan", h.StartVulnerabilityScan).Methods("POST")
	router.HandleFunc("/api/security/scan/{scanId}", h.GetScanResults).Methods("GET")
	router.HandleFunc("/api/security/cluster/{clusterId}/state", h.GetClusterSecurityState).Methods("GET")

	// Audit routes
	router.HandleFunc("/api/security/audit/events", h.GetAuditEvents).Methods("GET")
	router.HandleFunc("/api/security/audit/export", h.ExportAuditLog).Methods("GET")
	router.HandleFunc("/api/security/audit/statistics", h.GetAuditStatistics).Methods("GET")

	// RBAC routes
	router.HandleFunc("/api/security/rbac/roles", h.GetRoles).Methods("GET")
	router.HandleFunc("/api/security/rbac/roles", h.CreateRole).Methods("POST")
	router.HandleFunc("/api/security/rbac/roles/{roleId}", h.UpdateRole).Methods("PUT")
	router.HandleFunc("/api/security/rbac/roles/{roleId}", h.DeleteRole).Methods("DELETE")
	router.HandleFunc("/api/security/rbac/permissions", h.GetPermissions).Methods("GET")
	router.HandleFunc("/api/security/rbac/user/{userId}/roles", h.GetUserRoles).Methods("GET")
	router.HandleFunc("/api/security/rbac/user/{userId}/roles", h.AssignUserRoles).Methods("POST")
	router.HandleFunc("/api/security/rbac/user/{userId}/permissions", h.GetUserPermissions).Methods("GET")

	// WebSocket endpoint for real-time security events
	router.HandleFunc("/api/security/events/stream", h.StreamSecurityEvents)
}

func (h *SecurityHandlers) respondJSON(w http.ResponseWriter, status int, payload interface{}) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(payload)
}

// respondError answers a handler failure. A 4xx carries the error text, which
// describes the caller's mistake; a missing row answers "not found"; a 5xx
// answers a fixed sentence and logs the cause, so storage and driver errors
// never reach the client.
func respondError(w http.ResponseWriter, status int, err error) {
	switch {
	case status >= http.StatusInternalServerError:
		log.Printf("security handler: %d: %v", status, err)
		http.Error(w, http.StatusText(status), status)
	case errors.Is(err, sql.ErrNoRows):
		http.Error(w, "not found", status)
	default:
		http.Error(w, err.Error(), status)
	}
}

func (h *SecurityHandlers) respondUnsupported(w http.ResponseWriter, r *http.Request, capability string) {
	h.respondJSON(w, http.StatusNotImplemented, map[string]interface{}{
		"error":     "not_supported",
		"message":   capability + " is not supported by the canonical backend yet",
		"path":      r.URL.Path,
		"supported": false,
		"timestamp": time.Now().UTC(),
	})
}

func userIDFromRequest(r *http.Request, explicitUserID string) string {
	if userID, ok := r.Context().Value("user_id").(string); ok {
		if trimmed := strings.TrimSpace(userID); trimmed != "" {
			return trimmed
		}
	}
	if trimmed := strings.TrimSpace(explicitUserID); trimmed != "" {
		return trimmed
	}
	if queryUserID := strings.TrimSpace(r.URL.Query().Get("user_id")); queryUserID != "" {
		return queryUserID
	}
	return ""
}

const auditWriteTimeout = 5 * time.Second

// recordAudit stores event, naming the authenticated caller as the actor unless
// the event names one. The write outlives a client disconnect.
func (h *SecurityHandlers) recordAudit(ctx context.Context, event *audit.AuditEvent) error {
	if h.auditLogger == nil {
		return errors.New("audit logging is not configured")
	}
	if event.UserID == "" {
		event.UserID, _ = ctx.Value("user_id").(string)
	}
	if event.Actor == "" {
		event.Actor = event.UserID
	}
	ctx, cancel := context.WithTimeout(context.WithoutCancel(ctx), auditWriteTimeout)
	defer cancel()
	return h.auditLogger.LogEvent(ctx, event)
}

// logAudit records an action that already happened; a storage failure is logged.
func (h *SecurityHandlers) logAudit(ctx context.Context, event *audit.AuditEvent) {
	if h.auditLogger == nil || event == nil {
		return
	}
	if err := h.recordAudit(ctx, event); err != nil {
		log.Printf("audit log error: %v", err)
	}
}

func (h *SecurityHandlers) listAuditEvents(ctx context.Context, filter *audit.AuditFilter) ([]*audit.AuditEvent, error) {
	if h.auditLogger == nil {
		return nil, fmt.Errorf("audit logging is not configured")
	}
	return h.auditLogger.QueryEvents(ctx, filter)
}

// forEachAuditEvent visits matching events, oldest first, without loading them all.
func (h *SecurityHandlers) forEachAuditEvent(ctx context.Context, filter audit.AuditFilter, fn func(*audit.AuditEvent) error) error {
	if h.auditLogger == nil {
		return fmt.Errorf("audit logging is not configured")
	}
	return h.auditLogger.ForEachEvent(ctx, filter, fn)
}

// threatsFrom lists the critical and high findings of records, newest first.
func threatsFrom(records []*scanRecord, limit int) []SecurityThreat {
	threats := make([]SecurityThreat, 0)
	for _, record := range records {
		for _, finding := range record.Results.Findings {
			if finding.Severity != SeverityCritical && finding.Severity != SeverityHigh {
				continue
			}
			threats = append(threats, SecurityThreat{
				ID:          finding.ID,
				Severity:    finding.Severity,
				Title:       finding.Title,
				Description: finding.Description,
				Source:      "vulnerability_scan",
				Target:      finding.Target,
				Timestamp:   finding.DiscoveredAt,
				Metadata: map[string]interface{}{
					"category": finding.Category,
					"scan_id":  record.ScanID,
				},
			})
		}
	}

	slices.SortFunc(threats, func(a, b SecurityThreat) int {
		return cmp.Compare(b.Timestamp.UnixNano(), a.Timestamp.UnixNano())
	})
	if limit > 0 && len(threats) > limit {
		return threats[:limit]
	}
	return threats
}

func (h *SecurityHandlers) buildSecurityEvents(ctx context.Context, limit int) []SecurityEvent {
	events := make([]SecurityEvent, 0)

	records, err := h.scans.history(ctx, limit)
	if err != nil {
		log.Printf("security event stream: %v", err)
	}
	for _, record := range records {
		if record.Status != "completed" || record.Results == nil {
			continue
		}
		message := "Security scan completed"
		severity := SeverityInfo
		if record.Results.Summary.Critical > 0 {
			severity = SeverityCritical
			message = fmt.Sprintf("Security scan completed with %d critical findings", record.Results.Summary.Critical)
		} else if record.Results.Summary.High > 0 {
			severity = SeverityHigh
			message = fmt.Sprintf("Security scan completed with %d high findings", record.Results.Summary.High)
		}

		events = append(events, SecurityEvent{
			ID:        record.ScanID,
			Type:      "scan.completed",
			Severity:  severity,
			Message:   message,
			Source:    "security_scan",
			Timestamp: record.StartedAt,
			Metadata: map[string]interface{}{
				"status":     record.Status,
				"targets":    record.Targets,
				"scan_types": record.ScanTypes,
			},
		})
	}

	auditEvents, err := h.listAuditEvents(ctx, &audit.AuditFilter{Limit: limit})
	if err != nil {
		log.Printf("security event stream: %v", err)
	}
	for _, event := range auditEvents {
		// Same id and shape as GetSecurityEvents, so a client merges the two.
		events = append(events, SecurityEvent{
			ID:        event.ID,
			Type:      normalizeAuditType(event),
			Severity:  FindingSeverity(normalizeAuditSeverity(event)),
			Message:   describeAuditEvent(event),
			Source:    event.Resource,
			Action:    strings.ToLower(string(event.Action)),
			Result:    normalizeAuditResult(event),
			User:      event.Actor,
			Resource:  event.Resource,
			Timestamp: event.Timestamp,
		})
	}

	slices.SortFunc(events, func(a, b SecurityEvent) int {
		return cmp.Compare(b.Timestamp.UnixNano(), a.Timestamp.UnixNano())
	})
	if limit > 0 && len(events) > limit {
		return events[:limit]
	}
	return events
}

func describeAuditEvent(event *audit.AuditEvent) string {
	if event == nil {
		return "audit event"
	}
	if event.Details != nil {
		if description, ok := event.Details["description"].(string); ok && strings.TrimSpace(description) != "" {
			return description
		}
	}
	return fmt.Sprintf("%s %s on %s", event.UserID, event.Action, event.Resource)
}

func vulnerabilitySummary(records []*scanRecord) map[string]int {
	summary := map[string]int{
		"total":    0,
		"critical": 0,
		"high":     0,
		"medium":   0,
		"low":      0,
		"info":     0,
	}

	for _, record := range records {
		if record == nil || record.Results == nil {
			continue
		}
		for _, finding := range record.Results.Findings {
			summary["total"]++
			severity := strings.ToLower(strings.TrimSpace(string(finding.Severity)))
			if _, ok := summary[severity]; ok {
				summary[severity]++
			}
		}
	}

	return summary
}

func scoreCompliance(records []*scanRecord, threats []SecurityThreat, auditEvents []*audit.AuditEvent) int {
	summary := vulnerabilitySummary(records)
	auditPenalty := 0
	for _, event := range auditEvents {
		if event == nil {
			continue
		}
		switch event.Result {
		case audit.ResultDenied:
			auditPenalty += 4
		case audit.ResultFailure:
			auditPenalty += 2
		}
	}

	score := 100 -
		(summary["critical"] * 14) -
		(summary["high"] * 6) -
		(summary["medium"] * 3) -
		(len(threats) * 8) -
		auditPenalty
	if score < 0 {
		return 0
	}
	if score > 100 {
		return 100
	}
	return score
}

func statusFromScore(score int) string {
	switch {
	case score >= 90:
		return "compliant"
	case score >= 75:
		return "partially_compliant"
	default:
		return "non_compliant"
	}
}

func complianceFrameworks(score int, summary map[string]int, threats []SecurityThreat, auditEvents []*audit.AuditEvent, checkedAt time.Time) []map[string]interface{} {
	accessScore := 100
	denied := 0
	failures := 0
	for _, event := range auditEvents {
		if event == nil {
			continue
		}
		switch event.Result {
		case audit.ResultDenied:
			denied++
			accessScore -= 8
		case audit.ResultFailure:
			failures++
			accessScore -= 4
		}
	}
	if accessScore < 0 {
		accessScore = 0
	}

	vulnerabilityScore := 100 - (summary["critical"] * 18) - (summary["high"] * 8) - (summary["medium"] * 3)
	if vulnerabilityScore < 0 {
		vulnerabilityScore = 0
	}

	incidentScore := 100 - (len(threats) * 12) - (denied * 2)
	if incidentScore < 0 {
		incidentScore = 0
	}

	framework := func(id string, name string, componentScore int, description string) map[string]interface{} {
		return map[string]interface{}{
			"id":           id,
			"name":         name,
			"status":       statusFromScore(componentScore),
			"score":        componentScore,
			"description":  description,
			"last_updated": checkedAt.UTC(),
		}
	}

	return []map[string]interface{}{
		framework(
			"access-control",
			"Access Control",
			accessScore,
			fmt.Sprintf("%d denied and %d failed privileged actions were observed in the audit trail.", denied, failures),
		),
		framework(
			"vulnerability-management",
			"Vulnerability Management",
			vulnerabilityScore,
			fmt.Sprintf("%d critical and %d high findings are currently unresolved.", summary["critical"], summary["high"]),
		),
		framework(
			"incident-response",
			"Incident Response",
			incidentScore,
			fmt.Sprintf("%d active high-severity incidents currently require follow-up.", len(threats)),
		),
		framework(
			"overall-security-posture",
			"Overall Security Posture",
			score,
			"Weighted aggregate of audit, vulnerability, and incident signals from the canonical backend.",
		),
	}
}

func normalizeThreatEvent(threat SecurityThreat) map[string]interface{} {
	status := "active"
	sourceIP := ""
	if threat.Metadata != nil {
		if value, ok := threat.Metadata["status"].(string); ok && strings.TrimSpace(value) != "" {
			status = strings.ToLower(strings.TrimSpace(value))
		}
		if value, ok := threat.Metadata["source_ip"].(string); ok && strings.TrimSpace(value) != "" {
			sourceIP = strings.TrimSpace(value)
		}
	}

	return map[string]interface{}{
		"id":          threat.ID,
		"timestamp":   threat.Timestamp.UTC(),
		"type":        "threat",
		"severity":    strings.ToLower(string(threat.Severity)),
		"source":      threat.Source,
		"resource":    threat.Target,
		"action":      "scan",
		"result":      status,
		"details":     threat.Description,
		"ip":          sourceIP,
		"title":       threat.Title,
		"description": threat.Description,
		"status":      status,
		"source_ip":   sourceIP,
	}
}

func normalizeAuditSeverity(event *audit.AuditEvent) string {
	if event == nil {
		return "low"
	}
	switch event.Result {
	case audit.ResultDenied:
		return "high"
	case audit.ResultFailure:
		return "medium"
	default:
		return "low"
	}
}

func normalizeAuditResult(event *audit.AuditEvent) string {
	if event == nil {
		return "failure"
	}
	switch event.Result {
	case audit.ResultSuccess:
		return "success"
	case audit.ResultDenied:
		return "blocked"
	default:
		return "failure"
	}
}

func normalizeAuditType(event *audit.AuditEvent) string {
	if event == nil {
		return "anomaly"
	}

	resource := strings.ToLower(strings.TrimSpace(event.Resource))
	if resource == "2fa_setup" || resource == "2fa_verification" || strings.Contains(resource, "auth") {
		return "auth"
	}
	if event.Result == audit.ResultDenied {
		return "access"
	}
	switch event.Action {
	case audit.ActionWrite, audit.ActionUpdate, audit.ActionDelete, audit.ActionRotate:
		return "modification"
	default:
		return "anomaly"
	}
}

func normalizeAuditDescription(event *audit.AuditEvent) string {
	if event == nil {
		return "Audit event recorded."
	}
	if event.Details != nil {
		if value, ok := event.Details["description"].(string); ok && strings.TrimSpace(value) != "" {
			return strings.TrimSpace(value)
		}
	}
	if strings.TrimSpace(event.ErrorMsg) != "" {
		return strings.TrimSpace(event.ErrorMsg)
	}

	return fmt.Sprintf("%s %s on %s", strings.ToLower(string(event.Result)), strings.ToLower(string(event.Action)), event.Resource)
}

func normalizeAuditEvent(event *audit.AuditEvent) map[string]interface{} {
	ipAddress := strings.TrimSpace(event.ClientIP)
	if ipAddress == "" {
		ipAddress = strings.TrimSpace(event.IPAddress)
	}

	return map[string]interface{}{
		"id":        event.ID,
		"timestamp": event.Timestamp.UTC(),
		"type":      normalizeAuditType(event),
		"severity":  normalizeAuditSeverity(event),
		"source":    event.Resource,
		"user":      event.Actor,
		"resource":  event.Resource,
		"action":    strings.ToLower(string(event.Action)),
		"result":    normalizeAuditResult(event),
		"details":   normalizeAuditDescription(event),
		"ip":        ipAddress,
	}
}

func incidentSeverityFromAudit(event *audit.AuditEvent) string {
	if event == nil {
		return "medium"
	}
	switch event.Result {
	case audit.ResultDenied:
		return "high"
	case audit.ResultFailure:
		return "medium"
	default:
		return "low"
	}
}

func incidentFromThreat(threat SecurityThreat) map[string]interface{} {
	status := "investigating"
	if threat.Metadata != nil {
		if value, ok := threat.Metadata["status"].(string); ok && strings.TrimSpace(value) != "" {
			status = strings.ToLower(strings.TrimSpace(value))
		}
	}
	if status == "active" {
		status = "investigating"
	}

	sourceIP := ""
	if threat.Metadata != nil {
		if value, ok := threat.Metadata["source_ip"].(string); ok && strings.TrimSpace(value) != "" {
			sourceIP = strings.TrimSpace(value)
		}
	}

	return map[string]interface{}{
		"id":          threat.ID,
		"title":       threat.Title,
		"description": threat.Description,
		"status":      status,
		"severity":    strings.ToLower(string(threat.Severity)),
		"timestamp":   threat.Timestamp.UTC(),
		"createdAt":   threat.Timestamp.UTC(),
		"source":      threat.Source,
		"source_ip":   sourceIP,
		"target":      threat.Target,
	}
}

func incidentFromAudit(event *audit.AuditEvent) map[string]interface{} {
	status := "resolved"
	switch event.Result {
	case audit.ResultDenied:
		status = "blocked"
	case audit.ResultFailure:
		status = "investigating"
	}

	ipAddress := strings.TrimSpace(event.ClientIP)
	if ipAddress == "" {
		ipAddress = strings.TrimSpace(event.IPAddress)
	}

	return map[string]interface{}{
		"id":          fmt.Sprintf("audit-incident-%s", event.ID),
		"title":       strings.Title(strings.ReplaceAll(string(event.EventType), "_", " ")),
		"description": normalizeAuditDescription(event),
		"status":      status,
		"severity":    incidentSeverityFromAudit(event),
		"timestamp":   event.Timestamp.UTC(),
		"createdAt":   event.Timestamp.UTC(),
		"source":      event.Resource,
		"source_ip":   ipAddress,
		"user":        event.Actor,
	}
}

const (
	auditEventTypeSecurityEventAcknowledge audit.AuditEventType = "SECURITY_EVENT_ACKNOWLEDGE"
	auditEventTypeComplianceRecheck        audit.AuditEventType = "COMPLIANCE_RECHECK"
	auditEventTypeManualIncident           audit.AuditEventType = "MANUAL_SECURITY_INCIDENT"
)

// RetainedAuditEventTypes are the audit events that are records rather than a
// trail (manual incidents and acknowledgements); audit retention keeps them.
func RetainedAuditEventTypes() []audit.AuditEventType {
	return []audit.AuditEventType{auditEventTypeManualIncident, auditEventTypeSecurityEventAcknowledge}
}

// maxAcknowledgements bounds the newest acknowledgements applied to events.
const maxAcknowledgements = 1000

func auditEventDetailString(event *audit.AuditEvent, key string) string {
	if event == nil || event.Details == nil {
		return ""
	}
	value, ok := event.Details[key]
	if !ok {
		return ""
	}
	return strings.TrimSpace(fmt.Sprintf("%v", value))
}

func buildAcknowledgementIndex(events []*audit.AuditEvent) map[string]*audit.AuditEvent {
	acknowledgements := make(map[string]*audit.AuditEvent)
	for _, event := range events {
		if event == nil || event.EventType != auditEventTypeSecurityEventAcknowledge {
			continue
		}

		eventID := auditEventDetailString(event, "event_id")
		if eventID == "" {
			continue
		}

		if existing, ok := acknowledgements[eventID]; ok && existing.Timestamp.After(event.Timestamp) {
			continue
		}
		acknowledgements[eventID] = event
	}
	return acknowledgements
}

func applyAcknowledgements(events []map[string]interface{}, acknowledgements map[string]*audit.AuditEvent) {
	if len(acknowledgements) == 0 {
		return
	}

	for _, event := range events {
		eventID, _ := event["id"].(string)
		if eventID == "" {
			continue
		}

		ack, ok := acknowledgements[eventID]
		if !ok {
			continue
		}

		event["acknowledged"] = true
		event["acknowledged_at"] = ack.Timestamp.UTC()
		event["acknowledged_by"] = strings.TrimSpace(ack.Actor)
		event["status"] = "acknowledged"
		event["result"] = "success"

		details, _ := event["details"].(string)
		note := auditEventDetailString(ack, "note")
		if note != "" {
			event["details"] = fmt.Sprintf("%s (acknowledged by %s: %s)", details, ack.Actor, note)
		} else {
			event["details"] = fmt.Sprintf("%s (acknowledged by %s)", details, ack.Actor)
		}
	}
}

func incidentFromManualAudit(event *audit.AuditEvent) map[string]interface{} {
	status := auditEventDetailString(event, "status")
	if status == "" {
		status = "open"
	}

	severity := strings.ToLower(auditEventDetailString(event, "severity"))
	if severity == "" {
		severity = "medium"
	}

	incident := map[string]interface{}{
		"id":          fmt.Sprintf("manual-incident-%s", event.ID),
		"title":       auditEventDetailString(event, "title"),
		"description": normalizeAuditDescription(event),
		"status":      status,
		"severity":    severity,
		"timestamp":   event.Timestamp.UTC(),
		"createdAt":   event.Timestamp.UTC(),
		"source":      event.Resource,
		"user":        event.Actor,
	}
	if incidentType := auditEventDetailString(event, "type"); incidentType != "" {
		incident["type"] = incidentType
	}
	if systems := event.Details["affected_systems"]; systems != nil {
		incident["affectedSystems"] = systems
	}
	return incident
}

// 2FA Handlers

// twoFactorProof is the step-up proof a sensitive 2FA change carries in its
// body: the account password plus a current TOTP code or a backup code.
type twoFactorProof struct {
	Password     string `json:"password"`
	Code         string `json:"code"`
	IsBackupCode bool   `json:"is_backup_code,omitempty"`
}

func (p twoFactorProof) stepUp() auth.StepUp {
	return auth.StepUp{Password: p.Password, Code: p.Code, IsBackupCode: p.IsBackupCode}
}

// respondTwoFactorError maps a 2FA service error onto its status: a missing
// proof is 400, a wrong one 403 (not 401: the access token itself is fine),
// too many failures 429, a not-set-up user 404, a state conflict 409.
func respondTwoFactorError(w http.ResponseWriter, err error) {
	switch {
	case errors.Is(err, auth.ErrStepUpRequired):
		respondError(w, http.StatusBadRequest, err)
	case errors.Is(err, auth.ErrStepUpFailed):
		respondError(w, http.StatusForbidden, err)
	case errors.Is(err, auth.ErrTwoFactorRateLimited):
		respondError(w, http.StatusTooManyRequests, err)
	case errors.Is(err, auth.ErrTwoFactorNotEnabled), errors.Is(err, auth.ErrTwoFactorAlreadyEnabled):
		respondError(w, http.StatusConflict, err)
	case errors.Is(err, sql.ErrNoRows):
		respondError(w, http.StatusNotFound, err)
	default:
		respondError(w, http.StatusInternalServerError, err)
	}
}

// Setup2FA initiates 2FA setup. Replacing an enabled secret needs step-up.
func (h *SecurityHandlers) Setup2FA(w http.ResponseWriter, r *http.Request) {
	var req struct {
		UserID      string `json:"user_id"`
		AccountName string `json:"account_name"`
		twoFactorProof
	}

	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		http.Error(w, "Invalid request body", http.StatusBadRequest)
		return
	}

	req.UserID = userIDFromRequest(r, req.UserID)

	if req.UserID == "" || req.AccountName == "" {
		http.Error(w, "user_id and account_name are required", http.StatusBadRequest)
		return
	}

	response, err := h.twoFactorService.SetupTwoFactor(req.UserID, req.AccountName, req.stepUp())
	if err != nil {
		log.Printf("2FA setup error: %v", err)
		respondTwoFactorError(w, err)
		return
	}

	ctx := r.Context()
	h.logAudit(ctx, &audit.AuditEvent{
		UserID:   req.UserID,
		Resource: "2fa_setup",
		Action:   audit.ActionUpdate,
		Result:   audit.ResultSuccess,
		Details: map[string]interface{}{
			"description":  "2FA setup initiated",
			"account_name": req.AccountName,
		},
	})

	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(response)
}

// GenerateQRCode generates the QR code of a pending (not yet enabled) setup.
func (h *SecurityHandlers) GenerateQRCode(w http.ResponseWriter, r *http.Request) {
	userID := userIDFromRequest(r, "")
	if userID == "" {
		http.Error(w, "user_id is required", http.StatusBadRequest)
		return
	}

	qrCode, err := h.twoFactorService.GenerateQRCode(userID)
	if errors.Is(err, auth.ErrTwoFactorAlreadyEnabled) {
		respondError(w, http.StatusConflict, err)
		return
	}
	if err != nil {
		log.Printf("QR code generation error: %v", err)
		http.Error(w, "Failed to generate QR code", http.StatusInternalServerError)
		return
	}

	w.Header().Set("Content-Type", "image/png")
	w.Write(qrCode)
}

// Verify2FA verifies a 2FA code
func (h *SecurityHandlers) Verify2FA(w http.ResponseWriter, r *http.Request) {
	var req auth.TwoFactorVerifyRequest

	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		http.Error(w, "Invalid request body", http.StatusBadRequest)
		return
	}

	req.UserID = userIDFromRequest(r, req.UserID)
	if req.UserID == "" {
		http.Error(w, "user_id is required", http.StatusBadRequest)
		return
	}

	response, err := h.twoFactorService.VerifyCode(req)
	if err != nil {
		log.Printf("2FA verification error: %v", err)
		http.Error(w, "Verification failed", http.StatusInternalServerError)
		return
	}

	ctx := r.Context()
	result := audit.ResultSuccess
	if !response.Valid {
		result = audit.ResultFailure
	}
	h.logAudit(ctx, &audit.AuditEvent{
		UserID:   req.UserID,
		Resource: "2fa_verification",
		Action:   audit.ActionRead,
		Result:   result,
		Details: map[string]interface{}{
			"description":    fmt.Sprintf("2FA verification attempt: %t", response.Valid),
			"success":        response.Valid,
			"is_backup_code": req.IsBackupCode,
		},
	})

	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(response)
}

// Enable2FA enables 2FA for a user after verification
func (h *SecurityHandlers) Enable2FA(w http.ResponseWriter, r *http.Request) {
	var req struct {
		UserID string `json:"user_id"`
		Code   string `json:"code"`
	}

	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		http.Error(w, "Invalid request body", http.StatusBadRequest)
		return
	}

	req.UserID = userIDFromRequest(r, req.UserID)
	if req.UserID == "" {
		http.Error(w, "user_id is required", http.StatusBadRequest)
		return
	}

	if err := h.twoFactorService.VerifyAndEnable(req.UserID, req.Code); err != nil {
		log.Printf("2FA enable error: %v", err)
		http.Error(w, err.Error(), http.StatusBadRequest)
		return
	}

	ctx := r.Context()
	h.logAudit(ctx, &audit.AuditEvent{
		UserID:   req.UserID,
		Resource: "2fa_configuration",
		Action:   audit.ActionUpdate,
		Result:   audit.ResultSuccess,
		Details: map[string]interface{}{
			"description": "2FA enabled for user",
		},
	})

	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(map[string]interface{}{
		"success": true,
		"message": "2FA enabled successfully",
	})
}

// Disable2FA disables 2FA after step-up confirmation and ends every other
// session of the user.
func (h *SecurityHandlers) Disable2FA(w http.ResponseWriter, r *http.Request) {
	var req struct {
		UserID string `json:"user_id"`
		twoFactorProof
	}

	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		http.Error(w, "Invalid request body", http.StatusBadRequest)
		return
	}

	req.UserID = userIDFromRequest(r, req.UserID)
	if req.UserID == "" {
		http.Error(w, "user_id is required", http.StatusBadRequest)
		return
	}

	sessionID, _ := r.Context().Value("session_id").(string)
	revoked, err := h.twoFactorService.DisableTwoFactor(req.UserID, sessionID, req.stepUp())
	if err != nil {
		log.Printf("2FA disable error: %v", err)
		respondTwoFactorError(w, err)
		return
	}

	ctx := r.Context()
	h.logAudit(ctx, &audit.AuditEvent{
		UserID:   req.UserID,
		Resource: "2fa_configuration",
		Action:   audit.ActionUpdate,
		Result:   audit.ResultSuccess,
		Details: map[string]interface{}{
			"description":      "2FA disabled for user",
			"revoked_sessions": revoked,
		},
	})

	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(map[string]interface{}{
		"success":          true,
		"message":          "2FA disabled successfully",
		"revoked_sessions": revoked,
	})
}

// GetBackupCodes reports how many backup codes remain. The codes are shown
// once, when generated, and are stored only as digests.
func (h *SecurityHandlers) GetBackupCodes(w http.ResponseWriter, r *http.Request) {
	userID := userIDFromRequest(r, "")
	if userID == "" {
		http.Error(w, "user_id is required", http.StatusBadRequest)
		return
	}

	remaining, err := h.twoFactorService.RemainingBackupCodes(userID)
	if err != nil {
		log.Printf("Get backup codes error: %v", err)
		respondTwoFactorError(w, err)
		return
	}

	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(map[string]interface{}{
		"backup_codes_remaining": remaining,
	})
}

// RegenerateBackupCodes replaces the backup codes after step-up confirmation
// and returns the new codes, the only time they are readable.
func (h *SecurityHandlers) RegenerateBackupCodes(w http.ResponseWriter, r *http.Request) {
	var req struct {
		UserID string `json:"user_id"`
		twoFactorProof
	}

	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		http.Error(w, "Invalid request body", http.StatusBadRequest)
		return
	}

	req.UserID = userIDFromRequest(r, req.UserID)
	if req.UserID == "" {
		http.Error(w, "user_id is required", http.StatusBadRequest)
		return
	}

	codes, err := h.twoFactorService.RegenerateBackupCodes(req.UserID, req.stepUp())
	if err != nil {
		log.Printf("Regenerate backup codes error: %v", err)
		respondTwoFactorError(w, err)
		return
	}

	ctx := r.Context()
	h.logAudit(ctx, &audit.AuditEvent{
		UserID:   req.UserID,
		Resource: "2fa_backup_codes",
		Action:   audit.ActionUpdate,
		Result:   audit.ResultSuccess,
		Details: map[string]interface{}{
			"description": "2FA backup codes regenerated",
		},
	})

	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(map[string]interface{}{
		"backup_codes": codes,
	})
}

// Get2FAStatus returns 2FA status for a user
func (h *SecurityHandlers) Get2FAStatus(w http.ResponseWriter, r *http.Request) {
	userID := userIDFromRequest(r, "")
	if userID == "" {
		http.Error(w, "user_id is required", http.StatusBadRequest)
		return
	}

	info, err := h.twoFactorService.GetUserTwoFactorInfo(userID)
	if errors.Is(err, sql.ErrNoRows) {
		// User doesn't have 2FA setup
		w.Header().Set("Content-Type", "application/json")
		json.NewEncoder(w).Encode(map[string]interface{}{
			"enabled": false,
			"setup":   false,
		})
		return
	}
	if err != nil {
		respondError(w, http.StatusServiceUnavailable, err)
		return
	}
	remaining := 0
	if info.Enabled {
		remaining, _ = h.twoFactorService.RemainingBackupCodes(userID)
	}

	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(map[string]interface{}{
		"enabled":                info.Enabled,
		"setup":                  true,
		"setup_at":               info.SetupAt,
		"last_used":              info.LastUsed,
		"algorithm":              info.Algorithm,
		"digits":                 info.Digits,
		"period":                 info.Period,
		"backup_codes_remaining": remaining,
	})
}

// Security Monitoring Handlers

// GetThreats returns current security threats
func (h *SecurityHandlers) GetThreats(w http.ResponseWriter, r *http.Request) {
	threats, err := h.currentThreats(r.Context(), 100)
	if err != nil {
		respondError(w, http.StatusInternalServerError, err)
		return
	}
	normalized := make([]map[string]interface{}, 0, len(threats))
	for _, threat := range threats {
		normalized = append(normalized, normalizeThreatEvent(threat))
	}

	response := map[string]interface{}{
		"threats":    normalized,
		"count":      len(normalized),
		"updated_at": time.Now(),
	}

	h.respondJSON(w, http.StatusOK, response)
}

// GetVulnerabilities returns the newest scan records (`scans`) plus the current
// findings and severity counts.
func (h *SecurityHandlers) GetVulnerabilities(w http.ResponseWriter, r *http.Request) {
	history, err := h.scans.history(r.Context(), scanHistoryLimit)
	if err != nil {
		respondError(w, http.StatusInternalServerError, err)
		return
	}
	current, err := h.currentScans(r.Context())
	if err != nil {
		respondError(w, http.StatusInternalServerError, err)
		return
	}

	findings := make([]SecurityFinding, 0)
	var lastScan *time.Time
	for _, record := range current {
		findings = append(findings, record.Results.Findings...)
		if record.CompletedAt != nil && (lastScan == nil || record.CompletedAt.After(*lastScan)) {
			lastScan = record.CompletedAt
		}
	}

	slices.SortFunc(findings, func(a, b SecurityFinding) int {
		return cmp.Compare(b.DiscoveredAt.UnixNano(), a.DiscoveredAt.UnixNano())
	})

	response := map[string]interface{}{
		"vulnerabilities": findings,
		"summary":         vulnerabilitySummary(current),
		"last_scan":       nil,
		"scans":           history,
	}
	if lastScan != nil {
		response["last_scan"] = lastScan.UTC()
	}

	h.respondJSON(w, http.StatusOK, response)
}

// GetComplianceStatus returns compliance status
func (h *SecurityHandlers) GetComplianceStatus(w http.ResponseWriter, r *http.Request) {
	records, err := h.currentScans(r.Context())
	if err != nil {
		respondError(w, http.StatusInternalServerError, err)
		return
	}
	threats := threatsFrom(records, 200)
	auditEvents, err := h.listAuditEvents(r.Context(), &audit.AuditFilter{Limit: 250})
	if err != nil {
		respondError(w, http.StatusInternalServerError, err)
		return
	}

	checkedAt := time.Now().UTC()
	summary := vulnerabilitySummary(records)
	score := scoreCompliance(records, threats, auditEvents)

	response := map[string]interface{}{
		"score":            score,
		"compliance_score": score,
		"frameworks":       complianceFrameworks(score, summary, threats, auditEvents, checkedAt),
		"last_updated":     checkedAt,
		"summary": map[string]interface{}{
			"vulnerabilities": summary,
			"active_threats":  len(threats),
			"audit_events":    len(auditEvents),
		},
	}

	h.respondJSON(w, http.StatusOK, response)
}

// TriggerComplianceCheck records a compliance re-check and immediately recomputes canonical status.
func (h *SecurityHandlers) TriggerComplianceCheck(w http.ResponseWriter, r *http.Request) {
	var req struct {
		RequirementID string `json:"requirement_id,omitempty"`
	}

	if r.Body != nil {
		_ = json.NewDecoder(r.Body).Decode(&req)
	}

	jobID := fmt.Sprintf("compliance-check-%d", time.Now().UTC().UnixNano())
	userID := userIDFromRequest(r, "")
	actor := userID
	if actor == "" {
		actor = "canonical-security"
	}

	h.logAudit(r.Context(), &audit.AuditEvent{
		UserID:      userID,
		Actor:       actor,
		Resource:    "compliance",
		ResourceID:  strings.TrimSpace(req.RequirementID),
		EventType:   auditEventTypeComplianceRecheck,
		Action:      audit.ActionUpdate,
		Result:      audit.ResultSuccess,
		Sensitivity: audit.SensitivityInternal,
		Details: map[string]interface{}{
			"job_id":         jobID,
			"requirement_id": strings.TrimSpace(req.RequirementID),
			"description":    "Compliance re-check triggered from canonical security surface",
		},
	})

	records, err := h.currentScans(r.Context())
	if err != nil {
		respondError(w, http.StatusInternalServerError, err)
		return
	}
	threats := threatsFrom(records, 200)
	auditEvents, err := h.listAuditEvents(r.Context(), &audit.AuditFilter{Limit: 250})
	if err != nil {
		respondError(w, http.StatusInternalServerError, err)
		return
	}

	summary := vulnerabilitySummary(records)
	score := scoreCompliance(records, threats, auditEvents)
	checkedAt := time.Now().UTC()

	h.respondJSON(w, http.StatusAccepted, map[string]interface{}{
		"jobId":                jobID,
		"status":               "completed",
		"requirementId":        strings.TrimSpace(req.RequirementID),
		"complianceScore":      score,
		"frameworks":           complianceFrameworks(score, summary, threats, auditEvents, checkedAt),
		"lastUpdated":          checkedAt,
		"activeThreats":        len(threats),
		"vulnerabilitySummary": summary,
	})
}

// ExportComplianceReport exports the current compliance posture in JSON or CSV.
func (h *SecurityHandlers) ExportComplianceReport(w http.ResponseWriter, r *http.Request) {
	records, err := h.currentScans(r.Context())
	if err != nil {
		respondError(w, http.StatusInternalServerError, err)
		return
	}
	threats := threatsFrom(records, 200)
	auditEvents, err := h.listAuditEvents(r.Context(), &audit.AuditFilter{Limit: 250})
	if err != nil {
		respondError(w, http.StatusInternalServerError, err)
		return
	}

	summary := vulnerabilitySummary(records)
	score := scoreCompliance(records, threats, auditEvents)
	checkedAt := time.Now().UTC()
	frameworks := complianceFrameworks(score, summary, threats, auditEvents, checkedAt)

	format := strings.ToLower(strings.TrimSpace(r.URL.Query().Get("format")))
	if format == "" {
		format = "json"
	}

	w.Header().Set("Content-Disposition", fmt.Sprintf("attachment; filename=compliance-report.%s", format))

	switch format {
	case "csv":
		w.Header().Set("Content-Type", "text/csv")
		_, _ = w.Write([]byte("framework_id,framework_name,status,score,last_updated,description\n"))
		for _, framework := range frameworks {
			description := strings.ReplaceAll(fmt.Sprintf("%v", framework["description"]), ",", " ")
			_, _ = w.Write([]byte(fmt.Sprintf("%v,%v,%v,%v,%v,%s\n",
				framework["id"],
				framework["name"],
				framework["status"],
				framework["score"],
				checkedAt.Format(time.RFC3339),
				description,
			)))
		}
	default:
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]interface{}{
			"score":            score,
			"compliance_score": score,
			"frameworks":       frameworks,
			"last_updated":     checkedAt,
			"summary": map[string]interface{}{
				"vulnerabilities": summary,
				"active_threats":  len(threats),
				"audit_events":    len(auditEvents),
			},
		})
	}
}

// GetIncidents returns security incidents
func (h *SecurityHandlers) GetIncidents(w http.ResponseWriter, r *http.Request) {
	limit := 50
	if limitStr := r.URL.Query().Get("limit"); limitStr != "" {
		if l, err := strconv.Atoi(limitStr); err == nil && l > 0 && l <= 1000 {
			limit = l
		}
	}

	threats, err := h.currentThreats(r.Context(), limit)
	if err != nil {
		respondError(w, http.StatusInternalServerError, err)
		return
	}
	incidents := make([]map[string]interface{}, 0, limit)
	for _, threat := range threats {
		incidents = append(incidents, incidentFromThreat(threat))
	}

	// Manual incidents and refused or failed actions are queried apart, so
	// routine audit traffic cannot push either out of the window. A manual
	// incident's result is success, so the two never overlap.
	manual, err := h.listAuditEvents(r.Context(), &audit.AuditFilter{EventTypes: []audit.AuditEventType{auditEventTypeManualIncident}, Limit: limit})
	if err != nil {
		respondError(w, http.StatusInternalServerError, err)
		return
	}
	for _, event := range manual {
		incidents = append(incidents, incidentFromManualAudit(event))
	}
	refused, err := h.listAuditEvents(r.Context(), &audit.AuditFilter{Results: []audit.AuditResult{audit.ResultDenied, audit.ResultFailure}, Limit: limit})
	if err != nil {
		respondError(w, http.StatusInternalServerError, err)
		return
	}
	for _, event := range refused {
		incidents = append(incidents, incidentFromAudit(event))
	}

	slices.SortFunc(incidents, func(a, b map[string]interface{}) int {
		left, _ := a["timestamp"].(time.Time)
		right, _ := b["timestamp"].(time.Time)
		return cmp.Compare(right.UnixNano(), left.UnixNano())
	})
	if len(incidents) > limit {
		incidents = incidents[:limit]
	}

	response := map[string]interface{}{
		"incidents":  incidents,
		"total":      len(incidents),
		"limit":      limit,
		"updated_at": time.Now().UTC(),
	}

	h.respondJSON(w, http.StatusOK, response)
}

// CreateSecurityIncident records a manual security incident in the canonical audit trail.
func (h *SecurityHandlers) CreateSecurityIncident(w http.ResponseWriter, r *http.Request) {
	var req struct {
		Title           string   `json:"title"`
		Description     string   `json:"description"`
		Severity        string   `json:"severity"`
		Type            string   `json:"type"`
		AffectedSystems []string `json:"affectedSystems"`
	}

	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		http.Error(w, "Invalid request body", http.StatusBadRequest)
		return
	}

	req.Title = strings.TrimSpace(req.Title)
	req.Description = strings.TrimSpace(req.Description)
	req.Severity = strings.ToLower(strings.TrimSpace(req.Severity))
	if req.Title == "" || req.Description == "" {
		http.Error(w, "title and description are required", http.StatusBadRequest)
		return
	}
	switch req.Severity {
	case "critical", "high", "medium", "low":
	default:
		req.Severity = "medium"
	}

	userID := userIDFromRequest(r, "")
	actor := userID
	if actor == "" {
		actor = "canonical-security"
	}
	incidentID := uuid.NewString()
	recordedAt := time.Now().UTC()

	if err := h.recordAudit(r.Context(), &audit.AuditEvent{
		ID:          incidentID,
		Timestamp:   recordedAt,
		UserID:      userID,
		Actor:       actor,
		Resource:    "security_incident",
		ResourceID:  incidentID,
		EventType:   auditEventTypeManualIncident,
		Action:      audit.ActionWrite,
		Result:      audit.ResultSuccess,
		Sensitivity: audit.SensitivityInternal,
		Details: map[string]interface{}{
			"title":            req.Title,
			"description":      req.Description,
			"severity":         req.Severity,
			"type":             strings.TrimSpace(req.Type),
			"status":           "open",
			"affected_systems": req.AffectedSystems,
		},
	}); err != nil {
		respondError(w, http.StatusInternalServerError, err)
		return
	}

	h.respondJSON(w, http.StatusCreated, map[string]interface{}{
		"incidentId": incidentID,
		"status":     "open",
		"createdAt":  recordedAt,
	})
}

// GetSecurityEvents returns recent security events
func (h *SecurityHandlers) GetSecurityEvents(w http.ResponseWriter, r *http.Request) {
	limit := 100
	if limitStr := r.URL.Query().Get("limit"); limitStr != "" {
		if l, err := strconv.Atoi(limitStr); err == nil && l > 0 && l <= 1000 {
			limit = l
		}
	}

	events := make([]map[string]interface{}, 0, limit)
	threats, err := h.currentThreats(r.Context(), limit)
	if err != nil {
		respondError(w, http.StatusInternalServerError, err)
		return
	}
	for _, threat := range threats {
		events = append(events, normalizeThreatEvent(threat))
	}

	filter := &audit.AuditFilter{Limit: limit}
	if userID := strings.TrimSpace(r.URL.Query().Get("user_id")); userID != "" {
		filter.UserID = userID
	}
	if userID := strings.TrimSpace(r.URL.Query().Get("user")); userID != "" && filter.UserID == "" {
		filter.UserID = userID
	}
	if action := strings.TrimSpace(r.URL.Query().Get("action")); action != "" {
		filter.Action = action
	}
	if resource := strings.TrimSpace(r.URL.Query().Get("resource")); resource != "" {
		filter.Resource = resource
	}

	auditEvents, err := h.listAuditEvents(r.Context(), filter)
	if err != nil {
		respondError(w, http.StatusInternalServerError, err)
		return
	}
	for _, event := range auditEvents {
		events = append(events, normalizeAuditEvent(event))
	}
	// Acknowledgements are queried apart: they apply however old they are
	// relative to the listed events.
	acknowledgements, err := h.listAuditEvents(r.Context(), &audit.AuditFilter{EventTypes: []audit.AuditEventType{auditEventTypeSecurityEventAcknowledge}, Limit: maxAcknowledgements})
	if err != nil {
		respondError(w, http.StatusInternalServerError, err)
		return
	}
	applyAcknowledgements(events, buildAcknowledgementIndex(acknowledgements))

	if severity := strings.ToLower(strings.TrimSpace(r.URL.Query().Get("severity"))); severity != "" && severity != "all" {
		filtered := events[:0]
		for _, event := range events {
			if eventSeverity, ok := event["severity"].(string); ok && eventSeverity == severity {
				filtered = append(filtered, event)
			}
		}
		events = filtered
	}
	if eventType := strings.ToLower(strings.TrimSpace(r.URL.Query().Get("type"))); eventType != "" && eventType != "all" {
		filtered := events[:0]
		for _, event := range events {
			if normalizedType, ok := event["type"].(string); ok && normalizedType == eventType {
				filtered = append(filtered, event)
			}
		}
		events = filtered
	}

	slices.SortFunc(events, func(a, b map[string]interface{}) int {
		left, _ := a["timestamp"].(time.Time)
		right, _ := b["timestamp"].(time.Time)
		return cmp.Compare(right.UnixNano(), left.UnixNano())
	})
	if len(events) > limit {
		events = events[:limit]
	}

	response := map[string]interface{}{
		"events": events,
		"total":  len(events),
		"limit":  limit,
	}

	h.respondJSON(w, http.StatusOK, response)
}

// AcknowledgeSecurityEvent records acknowledgement state for a derived security event.
func (h *SecurityHandlers) AcknowledgeSecurityEvent(w http.ResponseWriter, r *http.Request) {
	vars := mux.Vars(r)
	eventID := strings.TrimSpace(vars["eventId"])
	if eventID == "" {
		http.Error(w, "eventId is required", http.StatusBadRequest)
		return
	}

	var req struct {
		Note string `json:"note,omitempty"`
	}
	if r.Body != nil {
		_ = json.NewDecoder(r.Body).Decode(&req)
	}

	userID := userIDFromRequest(r, "")
	actor := userID
	if actor == "" {
		actor = "canonical-security"
	}
	acknowledgedAt := time.Now().UTC()

	if err := h.recordAudit(r.Context(), &audit.AuditEvent{
		Timestamp:   acknowledgedAt,
		UserID:      userID,
		Actor:       actor,
		Resource:    "security_event",
		ResourceID:  eventID,
		EventType:   auditEventTypeSecurityEventAcknowledge,
		Action:      audit.ActionUpdate,
		Result:      audit.ResultSuccess,
		Sensitivity: audit.SensitivityInternal,
		Details: map[string]interface{}{
			"event_id":     eventID,
			"note":         strings.TrimSpace(req.Note),
			"description":  "Security event acknowledged",
			"acknowledged": true,
		},
	}); err != nil {
		respondError(w, http.StatusInternalServerError, err)
		return
	}

	h.respondJSON(w, http.StatusOK, map[string]interface{}{
		"eventId":        eventID,
		"acknowledged":   true,
		"acknowledgedAt": acknowledgedAt,
		"acknowledgedBy": actor,
	})
}

// StartVulnerabilityScan starts a vulnerability scan
func (h *SecurityHandlers) StartVulnerabilityScan(w http.ResponseWriter, r *http.Request) {
	var req struct {
		Targets   []string   `json:"targets"`
		ScanTypes []ScanType `json:"scan_types"`
	}

	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		http.Error(w, "Invalid request body", http.StatusBadRequest)
		return
	}

	targets, err := validateScanTargets(req.Targets)
	if err != nil {
		respondError(w, http.StatusBadRequest, err)
		return
	}
	scanTypes, err := parseScanTypes(req.ScanTypes)
	if err != nil {
		respondError(w, http.StatusBadRequest, err)
		return
	}

	// Start scan asynchronously
	record := scanRecord{
		ScanID:    fmt.Sprintf("scan-%d", time.Now().UnixNano()),
		Status:    "started",
		Targets:   targets,
		ScanTypes: scanTypes,
		StartedAt: time.Now().UTC(),
	}
	if err := h.scans.save(r.Context(), record); err != nil {
		respondError(w, http.StatusInternalServerError, err)
		return
	}
	go h.runScan(record)

	response := map[string]interface{}{
		"scan_id":    record.ScanID,
		"status":     "started",
		"targets":    targets,
		"scan_types": scanTypes,
		"started_at": record.StartedAt,
	}

	h.respondJSON(w, http.StatusAccepted, response)
}

// scanSaveTimeout bounds storing a finished scan's outcome.
const scanSaveTimeout = 10 * time.Second

// runScan scans record's targets and stores the outcome.
func (h *SecurityHandlers) runScan(record scanRecord) {
	results, err := runLocalScan(context.Background(), record.ScanID, record.Targets, record.ScanTypes, record.StartedAt)
	completedAt := time.Now().UTC()
	record.CompletedAt = &completedAt
	if err != nil {
		log.Printf("Vulnerability scan failed: %v", err)
		record.Status, record.Error = "failed", err.Error()
	} else {
		log.Printf("Vulnerability scan completed: %s", record.ScanID)
		record.Status, record.Results = "completed", results
	}
	ctx, cancel := context.WithTimeout(context.Background(), scanSaveTimeout)
	defer cancel()
	if err := h.scans.save(ctx, record); err != nil {
		log.Printf("Vulnerability scan %s: storing the outcome: %v", record.ScanID, err)
	}
}

// GetScanResults returns vulnerability scan results
func (h *SecurityHandlers) GetScanResults(w http.ResponseWriter, r *http.Request) {
	vars := mux.Vars(r)
	scanID := vars["scanId"]

	record, err := h.scans.get(r.Context(), scanID)
	if errors.Is(err, errScanNotFound) {
		http.Error(w, "scan not found", http.StatusNotFound)
		return
	}
	if err != nil {
		respondError(w, http.StatusInternalServerError, err)
		return
	}

	response := map[string]interface{}{
		"scan_id":      record.ScanID,
		"status":       record.Status,
		"targets":      record.Targets,
		"scan_types":   record.ScanTypes,
		"started_at":   record.StartedAt,
		"completed_at": record.CompletedAt,
		"error":        record.Error,
		"results":      record.Results,
	}

	h.respondJSON(w, http.StatusOK, response)
}

// GetClusterSecurityState returns security state for a specific cluster
func (h *SecurityHandlers) GetClusterSecurityState(w http.ResponseWriter, r *http.Request) {
	h.respondUnsupported(w, r, "distributed cluster security state")
}

// Audit Handlers

// GetAuditEvents returns audit events
func (h *SecurityHandlers) GetAuditEvents(w http.ResponseWriter, r *http.Request) {
	limit := 100
	if limitStr := r.URL.Query().Get("limit"); limitStr != "" {
		if l, err := strconv.Atoi(limitStr); err == nil && l > 0 && l <= 1000 {
			limit = l
		}
	}

	filter := &audit.AuditFilter{
		Limit:    limit,
		UserID:   strings.TrimSpace(r.URL.Query().Get("user_id")),
		Action:   strings.TrimSpace(r.URL.Query().Get("action")),
		Resource: strings.TrimSpace(r.URL.Query().Get("resource")),
	}
	if filter.UserID == "" {
		filter.UserID = strings.TrimSpace(r.URL.Query().Get("user"))
	}
	events, err := h.listAuditEvents(r.Context(), filter)
	if err != nil {
		respondError(w, http.StatusInternalServerError, err)
		return
	}
	slices.SortFunc(events, func(a, b *audit.AuditEvent) int {
		return cmp.Compare(b.Timestamp.UnixNano(), a.Timestamp.UnixNano())
	})
	if len(events) > limit {
		events = events[:limit]
	}

	normalized := make([]map[string]interface{}, 0, len(events))
	for _, event := range events {
		normalized = append(normalized, normalizeAuditEvent(event))
	}

	response := map[string]interface{}{
		"events": normalized,
		"total":  len(normalized),
		"limit":  limit,
	}

	h.respondJSON(w, http.StatusOK, response)
}

// auditExportDeadline lets a large export stream past the server's write timeout.
const auditExportDeadline = 5 * time.Minute

// ExportAuditLog streams the whole audit log, oldest first, as CSV
// (?format=csv) or JSON.
func (h *SecurityHandlers) ExportAuditLog(w http.ResponseWriter, r *http.Request) {
	format := "json"
	if r.URL.Query().Get("format") == "csv" {
		format = "csv"
	}
	// Writers without deadlines (test recorders) keep the server's.
	_ = http.NewResponseController(w).SetWriteDeadline(time.Now().Add(auditExportDeadline))

	rows := csv.NewWriter(w)
	total := 0
	start := func() error {
		w.Header().Set("Content-Disposition", "attachment; filename=audit-log."+format)
		if format == "csv" {
			w.Header().Set("Content-Type", "text/csv")
			return rows.Write([]string{"timestamp", "event_type", "user_id", "action", "result", "resource", "description"})
		}
		w.Header().Set("Content-Type", "application/json")
		_, err := io.WriteString(w, `{"events":[`)
		return err
	}
	err := h.forEachAuditEvent(r.Context(), audit.AuditFilter{}, func(event *audit.AuditEvent) error {
		if total == 0 {
			if err := start(); err != nil {
				return err
			}
		}
		total++
		if format == "csv" {
			description, _ := event.Details["description"].(string)
			return rows.Write([]string{event.Timestamp.UTC().Format(time.RFC3339), string(event.EventType),
				event.UserID, string(event.Action), string(event.Result), event.Resource, description})
		}
		encoded, err := json.Marshal(event)
		if err != nil {
			return err
		}
		if total > 1 {
			if _, err := io.WriteString(w, ","); err != nil {
				return err
			}
		}
		_, err = w.Write(encoded)
		return err
	})
	if err != nil {
		if total == 0 {
			respondError(w, http.StatusInternalServerError, err)
			return
		}
		// The status is already sent: abort, so no client keeps a truncated log.
		log.Printf("audit export: %v", err)
		panic(http.ErrAbortHandler)
	}
	if total == 0 && start() != nil {
		return
	}
	if format == "csv" {
		rows.Flush()
		return
	}
	exportedAt, _ := json.Marshal(time.Now().UTC())
	_, _ = fmt.Fprintf(w, `],"exported_at":%s,"total_events":%d}`+"\n", exportedAt, total)
}

// auditStatisticsPeriods are the ?period= windows GetAuditStatistics counts.
var auditStatisticsPeriods = map[string]time.Duration{
	"last_24_hours": 24 * time.Hour,
	"last_7_days":   7 * 24 * time.Hour,
	"last_30_days":  30 * 24 * time.Hour,
}

// GetAuditStatistics returns audit statistics
func (h *SecurityHandlers) GetAuditStatistics(w http.ResponseWriter, r *http.Request) {
	period := r.URL.Query().Get("period")
	if period == "" {
		period = "last_30_days"
	}
	window, ok := auditStatisticsPeriods[period]
	if !ok {
		http.Error(w, "period must be last_24_hours, last_7_days or last_30_days", http.StatusBadRequest)
		return
	}
	since := time.Now().Add(-window)

	eventsByType := make(map[string]int)
	eventsByResult := make(map[string]int)
	eventsByAction := make(map[string]int)
	total, successCount := 0, 0
	err := h.forEachAuditEvent(r.Context(), audit.AuditFilter{StartTime: &since}, func(event *audit.AuditEvent) error {
		total++
		eventsByType[string(event.EventType)]++
		eventsByResult[string(event.Result)]++
		eventsByAction[string(event.Action)]++
		if event.Result == audit.ResultSuccess {
			successCount++
		}
		return nil
	})
	if err != nil {
		respondError(w, http.StatusInternalServerError, err)
		return
	}

	overallScore := 100
	if total > 0 {
		overallScore = int(float64(successCount) / float64(total) * 100)
	}

	response := map[string]interface{}{
		"total_events":     total,
		"events_by_type":   eventsByType,
		"events_by_result": eventsByResult,
		"events_by_action": eventsByAction,
		"overallScore":     overallScore,
		"period":           period,
	}

	h.respondJSON(w, http.StatusOK, response)
}

// RBAC Handlers

// GetRoles returns available roles
func (h *SecurityHandlers) GetRoles(w http.ResponseWriter, r *http.Request) {
	if h.rbacStore == nil {
		h.respondUnsupported(w, r, "RBAC role enumeration")
		return
	}

	roles, err := h.rbacStore.ListRoles(r.Context())
	if err != nil {
		respondError(w, http.StatusInternalServerError, err)
		return
	}

	h.respondJSON(w, http.StatusOK, map[string]interface{}{"roles": roles})
}

// GetPermissions returns available permissions
func (h *SecurityHandlers) GetPermissions(w http.ResponseWriter, r *http.Request) {
	if h.rbacStore == nil {
		h.respondUnsupported(w, r, "RBAC permission enumeration")
		return
	}

	permissions, err := h.rbacStore.ListPermissions(r.Context())
	if err != nil {
		respondError(w, http.StatusInternalServerError, err)
		return
	}

	h.respondJSON(w, http.StatusOK, map[string]interface{}{"permissions": permissions})
}

// CreateRole creates a new role in the DB-backed catalog
func (h *SecurityHandlers) CreateRole(w http.ResponseWriter, r *http.Request) {
	if h.rbacStore == nil {
		h.respondUnsupported(w, r, "RBAC role management")
		return
	}

	var req RoleDefinition
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		http.Error(w, "Invalid request body", http.StatusBadRequest)
		return
	}

	role, err := h.rbacStore.CreateRole(r.Context(), req)
	if err != nil {
		status := http.StatusInternalServerError
		if strings.Contains(err.Error(), "already exists") {
			status = http.StatusConflict
		} else if strings.Contains(err.Error(), "required") {
			status = http.StatusBadRequest
		}
		respondError(w, status, err)
		return
	}

	h.logAudit(r.Context(), &audit.AuditEvent{
		Resource:   "role",
		ResourceID: role.ID,
		Action:     audit.ActionWrite,
		Result:     audit.ResultSuccess,
		Details:    map[string]interface{}{"description": "Role created", "role": role},
	})

	h.respondJSON(w, http.StatusCreated, role)
}

// UpdateRole partially updates an existing role in the DB-backed catalog
func (h *SecurityHandlers) UpdateRole(w http.ResponseWriter, r *http.Request) {
	if h.rbacStore == nil {
		h.respondUnsupported(w, r, "RBAC role management")
		return
	}

	roleID := mux.Vars(r)["roleId"]

	var req RoleUpdate
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		http.Error(w, "Invalid request body", http.StatusBadRequest)
		return
	}

	role, err := h.rbacStore.UpdateRole(r.Context(), roleID, req)
	if err != nil {
		status := http.StatusInternalServerError
		if errors.Is(err, sql.ErrNoRows) {
			status = http.StatusNotFound
		} else if strings.Contains(err.Error(), "required") {
			status = http.StatusBadRequest
		}
		respondError(w, status, err)
		return
	}

	h.logAudit(r.Context(), &audit.AuditEvent{
		Resource:   "role",
		ResourceID: role.ID,
		Action:     audit.ActionUpdate,
		Result:     audit.ResultSuccess,
		Details:    map[string]interface{}{"description": "Role updated", "role": role},
	})

	h.respondJSON(w, http.StatusOK, role)
}

// DeleteRole removes a role from the DB-backed catalog
func (h *SecurityHandlers) DeleteRole(w http.ResponseWriter, r *http.Request) {
	if h.rbacStore == nil {
		h.respondUnsupported(w, r, "RBAC role management")
		return
	}

	roleID := mux.Vars(r)["roleId"]

	if err := h.rbacStore.DeleteRole(r.Context(), roleID); err != nil {
		status := http.StatusInternalServerError
		switch {
		case errors.Is(err, sql.ErrNoRows):
			status = http.StatusNotFound
		case errors.Is(err, ErrBuiltinRole), errors.Is(err, ErrRoleAssigned):
			status = http.StatusConflict
		case strings.Contains(err.Error(), "required"):
			status = http.StatusBadRequest
		}
		respondError(w, status, err)
		return
	}

	h.logAudit(r.Context(), &audit.AuditEvent{
		Resource:   "role",
		ResourceID: roleID,
		Action:     audit.ActionDelete,
		Result:     audit.ResultSuccess,
		Details:    map[string]interface{}{"description": "Role deleted"},
	})

	w.WriteHeader(http.StatusNoContent)
}

// GetUserRoles returns roles for a specific user
func (h *SecurityHandlers) GetUserRoles(w http.ResponseWriter, r *http.Request) {
	if h.rbacStore == nil {
		h.respondUnsupported(w, r, "user role lookup")
		return
	}

	vars := mux.Vars(r)
	userID := vars["userId"]

	roles, err := h.rbacStore.GetUserRoles(r.Context(), userID)
	if err != nil {
		status := http.StatusInternalServerError
		if errors.Is(err, sql.ErrNoRows) {
			status = http.StatusNotFound
		}
		respondError(w, status, err)
		return
	}

	h.respondJSON(w, http.StatusOK, map[string]interface{}{"user_id": userID, "roles": roles})
}

// AssignUserRoles assigns roles to a user
func (h *SecurityHandlers) AssignUserRoles(w http.ResponseWriter, r *http.Request) {
	if h.rbacStore == nil {
		h.respondUnsupported(w, r, "user role assignment")
		return
	}

	vars := mux.Vars(r)
	userID := vars["userId"]

	var req struct {
		Roles []string `json:"roles"`
	}

	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		http.Error(w, "Invalid request body", http.StatusBadRequest)
		return
	}

	roles, err := h.rbacStore.AssignUserRoles(r.Context(), userID, req.Roles)
	if err != nil {
		status := http.StatusInternalServerError
		switch {
		case errors.Is(err, sql.ErrNoRows):
			status = http.StatusNotFound
		case errors.Is(err, ErrSingleRole), errors.Is(err, ErrUnsupportedRole):
			status = http.StatusBadRequest
		}
		respondError(w, status, err)
		return
	}

	// The actor is the caller; the target account is the resource.
	h.logAudit(r.Context(), &audit.AuditEvent{
		Resource:   "user_roles",
		ResourceID: userID,
		Action:     audit.ActionUpdate,
		Result:     audit.ResultSuccess,
		Details:    map[string]interface{}{"roles": roles, "target_user_id": userID, "description": fmt.Sprintf("Role %s assigned to user %s", strings.Join(roles, ", "), userID)},
	})

	response := map[string]interface{}{
		"user_id": userID,
		"roles":   roles,
		"success": true,
	}

	h.respondJSON(w, http.StatusOK, response)
}

// GetUserPermissions returns effective permissions for a user
func (h *SecurityHandlers) GetUserPermissions(w http.ResponseWriter, r *http.Request) {
	if h.rbacStore == nil {
		h.respondUnsupported(w, r, "user permission lookup")
		return
	}

	vars := mux.Vars(r)
	userID := vars["userId"]

	permissions, err := h.rbacStore.GetUserPermissions(r.Context(), userID)
	if err != nil {
		status := http.StatusInternalServerError
		if errors.Is(err, sql.ErrNoRows) {
			status = http.StatusNotFound
		}
		respondError(w, status, err)
		return
	}

	h.respondJSON(w, http.StatusOK, map[string]interface{}{"user_id": userID, "permissions": permissions})
}

var upgrader = websocket.Upgrader{
	// "bearer" lets a browser authenticate the handshake with
	// Sec-WebSocket-Protocol: bearer, <token> (the route's auth middleware
	// checks it); browsers require the server to select the subprotocol.
	Subprotocols: []string{"bearer"},
	CheckOrigin: func(r *http.Request) bool {
		// In production, implement proper origin checking
		return true
	},
}

// StreamSecurityEvents handles WebSocket connections for real-time security events
func (h *SecurityHandlers) StreamSecurityEvents(w http.ResponseWriter, r *http.Request) {
	ctx := r.Context()

	// Upgrade connection to WebSocket
	conn, err := upgrader.Upgrade(w, r, nil)
	if err != nil {
		log.Printf("WebSocket upgrade failed: %v", err)
		return
	}
	defer conn.Close()

	// Log the connection
	h.logAudit(ctx, &audit.AuditEvent{
		UserID:   userIDFromRequest(r, ""),
		Resource: "websocket_connection",
		Action:   audit.ActionRead,
		Result:   audit.ResultSuccess,
		Details: map[string]interface{}{
			"description": "Security events WebSocket connection established",
			"remote_addr": r.RemoteAddr,
		},
	})

	// Create a ticker for periodic updates
	ticker := time.NewTicker(5 * time.Second)
	defer ticker.Stop()

	for {
		select {
		case <-ticker.C:
			events := h.buildSecurityEvents(ctx, 20)
			threats, err := h.currentThreats(ctx, 20)
			if err != nil {
				log.Printf("security event stream: %v", err)
				continue
			}
			summary := map[string]interface{}{
				"timestamp":            time.Now().UTC(),
				"events":               events,
				"threats":              threats,
				"total_events":         len(events),
				"total_active_threats": len(threats),
			}

			// Send the summary
			if err := conn.WriteJSON(summary); err != nil {
				log.Printf("WebSocket write error: %v", err)
				return
			}

		case <-ctx.Done():
			return
		}
	}
}
