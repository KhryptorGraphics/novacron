package main

import (
	"context"
	"database/sql"
	"fmt"
	"net/http"
	"sync"
	"time"

	"github.com/google/uuid"
	"github.com/gorilla/mux"
	"github.com/sirupsen/logrus"

	websocketapi "github.com/khryptorgraphics/novacron/backend/api/websocket"
	"github.com/khryptorgraphics/novacron/backend/core/orchestration/autoscaling"
	"github.com/khryptorgraphics/novacron/backend/core/orchestration/events"
	"github.com/khryptorgraphics/novacron/backend/core/orchestration/healing"
	core_vm "github.com/khryptorgraphics/novacron/backend/core/vm"
)

// --- bounded in-memory alert store backing GET /api/monitoring/alerts -----

// alertAudience says who may see an alert. A tenant alert is about one
// organization's VM: that organization's members and admins see it (org ""
// is a VM without an organization, matching requireOrgScope's legacy scope).
// Every other alert (hosts, nodes, the autoscaler, targets no organization
// owns) is infrastructure: admins only.
type alertAudience struct {
	tenant bool
	org    string
}

var infrastructureAudience = alertAudience{}

type storedAlert struct {
	ID             string                 `json:"id"`
	Type           string                 `json:"type"`
	Data           map[string]interface{} `json:"data"`
	Timestamp      time.Time              `json:"timestamp"`
	OrganizationID string                 `json:"organization_id,omitempty"`
	Acknowledged   bool                   `json:"acknowledged"`
	AcknowledgedBy string                 `json:"acknowledged_by,omitempty"`
	AcknowledgedAt *time.Time             `json:"acknowledged_at,omitempty"`

	audience alertAudience
}

// visibleTo applies the audience to a caller scope from requireOrgScope.
func (a storedAlert) visibleTo(scopeOrg string, isAdmin bool) bool {
	return isAdmin || (a.audience.tenant && a.audience.org == scopeOrg)
}

type alertStore struct {
	mu      sync.RWMutex
	items   []storedAlert
	maxKeep int
}

func newAlertStore(maxKeep int) *alertStore { return &alertStore{maxKeep: maxKeep} }

// add stores a, assigning an id when it has none, and returns the stored copy.
func (s *alertStore) add(a storedAlert) storedAlert {
	if a.ID == "" {
		a.ID = uuid.NewString()
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	s.items = append(s.items, a)
	if len(s.items) > s.maxKeep {
		s.items = s.items[len(s.items)-s.maxKeep:]
	}
	return a
}

// acknowledge marks the alert with this id acknowledged by user `by` and
// returns it. Acknowledging twice keeps the first acknowledgement. False when
// no stored alert with the id is visible to the caller (unknown, evicted, or
// outside the caller's scope).
func (s *alertStore) acknowledge(id, by, scopeOrg string, isAdmin bool) (storedAlert, bool) {
	s.mu.Lock()
	defer s.mu.Unlock()
	for i := range s.items {
		if s.items[i].ID != id {
			continue
		}
		if !s.items[i].visibleTo(scopeOrg, isAdmin) {
			return storedAlert{}, false
		}
		if !s.items[i].Acknowledged {
			now := time.Now().UTC()
			s.items[i].Acknowledged = true
			s.items[i].AcknowledgedBy = by
			s.items[i].AcknowledgedAt = &now
		}
		return s.items[i], true
	}
	return storedAlert{}, false
}

// list returns a newest-first snapshot of every stored alert.
func (s *alertStore) list() []storedAlert {
	return s.listVisible("", true)
}

// listVisible returns a newest-first snapshot of the alerts the caller scope
// may see.
func (s *alertStore) listVisible(scopeOrg string, isAdmin bool) []storedAlert {
	s.mu.RLock()
	defer s.mu.RUnlock()
	out := make([]storedAlert, 0, len(s.items))
	for i := len(s.items) - 1; i >= 0; i-- {
		if s.items[i].visibleTo(scopeOrg, isAdmin) {
			out = append(out, s.items[i])
		}
	}
	return out
}

// recentAlerts is the process-wide registry backing GET /api/monitoring/alerts,
// same pattern as the package-level restartSupervisor/transfers vars.
var recentAlerts = newAlertStore(200)

// listAlertsHandler serves GET /monitoring/alerts: the stored alerts the
// caller may see (their organization's VM alerts; admins see every alert).
func listAlertsHandler(store *alertStore) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		scopeOrg, isAdmin, _ := requireOrgScope(r.Context(), nil, "")
		writeJSON(w, http.StatusOK, store.listVisible(scopeOrg, isAdmin))
	}
}

// acknowledgeAlertHandler serves POST /monitoring/alerts/{id}/acknowledge:
// operators and admins mark a stored alert acknowledged; the answer is the
// alert, or 404 when the store holds no such alert visible to the caller.
func acknowledgeAlertHandler(store *alertStore) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		if !hasAnyRole(r.Context(), "operator", "admin", "super-admin") {
			writeJSONError(w, http.StatusForbidden, "insufficient permissions")
			return
		}
		scopeOrg, isAdmin, _ := requireOrgScope(r.Context(), nil, "")
		a, ok := store.acknowledge(mux.Vars(r)["id"], contextUserID(r), scopeOrg, isAdmin)
		if !ok {
			writeJSONError(w, http.StatusNotFound, "alert not found")
			return
		}
		writeJSON(w, http.StatusOK, a)
	}
}

// publishAndStoreAlert pushes an infrastructure alert (admins only) on
// /api/ws/alerts, stores it for GET /api/monitoring/alerts and returns the
// stored copy (with its id).
func publishAndStoreAlert(ws *websocketapi.WebSocketHandler, alertType, severity, title, description, source, status string) storedAlert {
	return publishAlertTo(ws, infrastructureAudience, alertType, severity, title, description, source, status)
}

// publishAlertTo is publishAndStoreAlert for an explicit audience.
func publishAlertTo(ws *websocketapi.WebSocketHandler, aud alertAudience, alertType, severity, title, description, source, status string) storedAlert {
	data := map[string]interface{}{
		"severity":    severity,
		"title":       title,
		"description": description,
		"source":      source,
		"status":      status,
	}
	ts := time.Now()
	stored := recentAlerts.add(storedAlert{Type: alertType, Data: data, Timestamp: ts, OrganizationID: aud.org, audience: aud})
	ws.PublishAlert(websocketapi.AlertMessage{Type: alertType, Data: data, Timestamp: ts, TenantScoped: aud.tenant, OrganizationID: aud.org})
	return stored
}

// vmAudienceResolver finds the audience of alerts about a VM: its
// organization from the VM's own config, else from its vms row. A VM this
// node knows neither way (or a target that is not a VM) is infrastructure.
type vmAudienceResolver struct {
	vmManager *core_vm.VMManager
	db        *sql.DB
}

func (r vmAudienceResolver) forVM(vm *core_vm.VM) alertAudience {
	if org := orgLabelForVM(vm.Config().OrganizationID); org != "" {
		return alertAudience{tenant: true, org: org}
	}
	return r.fromRow(vm.ID())
}

func (r vmAudienceResolver) forID(vmID string) alertAudience {
	if r.vmManager != nil {
		if vm, err := r.vmManager.GetVM(vmID); err == nil && vm != nil {
			return r.forVM(vm)
		}
	}
	return r.fromRow(vmID)
}

func (r vmAudienceResolver) fromRow(vmID string) alertAudience {
	if r.db == nil {
		return infrastructureAudience
	}
	if _, err := uuid.Parse(vmID); err != nil {
		return infrastructureAudience
	}
	ctx, cancel := context.WithTimeout(context.Background(), vmAudienceLookupTimeout)
	defer cancel()
	var org sql.NullString
	if err := r.db.QueryRowContext(ctx, `SELECT organization_id::text FROM vms WHERE id = $1`, vmID).Scan(&org); err != nil {
		return infrastructureAudience // unknown VM or failed lookup: admins only
	}
	return alertAudience{tenant: true, org: orgLabelForVM(org.String)}
}

// vmAudienceLookupTimeout bounds the vms-row lookup an event callback makes.
const vmAudienceLookupTimeout = 2 * time.Second

// --- eventBus -> alerts bridge ---------------------------------------------

// realtimeEventBridge subscribes to real, reachable orchestration events and
// republishes them as alerts-channel messages: healing health/recovery
// events, heartbeat-detected node failure/recovery (peerLiveness), and
// scale_up/scale_down autoscaler recommendations — no_action decisions
// (decision_made only) are not alerts. Healing targets are VMs: their alerts
// go to the VM's organization (vmAudience); node and autoscaler alerts are
// infrastructure.
type realtimeEventBridge struct {
	ws         *websocketapi.WebSocketHandler
	logger     *logrus.Logger
	vmAudience vmAudienceResolver
}

func newRealtimeEventBridge(ws *websocketapi.WebSocketHandler, logger *logrus.Logger) *realtimeEventBridge {
	return &realtimeEventBridge{ws: ws, logger: logger}
}

func (b *realtimeEventBridge) subscribe(ctx context.Context, bus events.EventBus) {
	register := func(t events.EventType, fn func(*events.OrchestrationEvent)) {
		h := events.NewEventHandlerFunc("realtime-"+string(t), string(t), func(_ context.Context, e *events.OrchestrationEvent) error {
			fn(e)
			return nil
		})
		if _, err := bus.Subscribe(ctx, []events.EventType{t}, h); err != nil {
			b.logger.WithError(err).WithField("event_type", t).Warn("realtime: subscribe failed")
		}
	}
	register(events.EventType(healing.EventTypeHealthDegraded), b.handleHealthDegraded)
	register(events.EventType(healing.EventTypeHealthRestored), b.handleHealthRestored)
	register(events.EventType(healing.EventTypeRecoveryStarted), b.handleRecoveryStarted)
	register(events.EventType(healing.EventTypeRecoveryCompleted), b.handleRecoveryCompleted)
	register(events.EventTypeScalingTriggered, b.handleScalingTriggered)
	register(events.EventTypeNodeFailure, b.handleNodeFailure)
	register(events.EventTypeNodeRecovered, b.handleNodeRecovered)
}

func (b *realtimeEventBridge) handleHealthDegraded(e *events.OrchestrationEvent) {
	status, _ := e.Data["status"].(*healing.HealthStatus)
	severity, desc := "medium", fmt.Sprintf("Health degraded for target %s", e.Target)
	if status != nil {
		if status.ConsecutiveFailures >= 10 {
			severity = "critical"
		} else if status.ConsecutiveFailures >= 5 {
			severity = "high"
		}
		if status.FailureReason != "" {
			desc = status.FailureReason
		}
	}
	publishAlertTo(b.ws, b.vmAudience.forID(e.Target), "security_alert", severity, fmt.Sprintf("Health degraded: %s", e.Target), desc, "healing-controller", "firing")
}

func (b *realtimeEventBridge) handleHealthRestored(e *events.OrchestrationEvent) {
	publishAlertTo(b.ws, b.vmAudience.forID(e.Target), "security_alert", "low", fmt.Sprintf("Health restored: %s", e.Target),
		fmt.Sprintf("Target %s is healthy again", e.Target), "healing-controller", "resolved")
}

func (b *realtimeEventBridge) handleRecoveryStarted(e *events.OrchestrationEvent) {
	failure, _ := e.Data["failure"].(*healing.FailureInfo)
	decision, _ := e.Data["decision"].(*healing.HealingDecision)
	desc, severity, strategy := fmt.Sprintf("Healing triggered for target %s", e.Target), "medium", ""
	if failure != nil {
		desc, severity = failure.Description, string(failure.Severity)
	}
	if decision != nil {
		strategy = decision.Strategy
	}
	publishAlertTo(b.ws, b.vmAudience.forID(e.Target), "security_alert", severity, fmt.Sprintf("Healing triggered (%s): %s", strategy, e.Target), desc, "healing-controller", "firing")
}

func (b *realtimeEventBridge) handleRecoveryCompleted(e *events.OrchestrationEvent) {
	result, _ := e.Data["result"].(*healing.HealingResult)
	title, severity, status, desc := fmt.Sprintf("Healing completed: %s", e.Target), "low", "resolved", "Recovery finished successfully"
	if result != nil && !result.Success {
		title, severity, status = fmt.Sprintf("Healing failed: %s", e.Target), "high", "firing"
		desc = "Recovery did not succeed"
		if n := len(result.RecoveryResults); n > 0 && result.RecoveryResults[n-1] != nil {
			desc = result.RecoveryResults[n-1].Message
		}
	}
	publishAlertTo(b.ws, b.vmAudience.forID(e.Target), "security_alert", severity, title, desc, "healing-controller", status)
}

func (b *realtimeEventBridge) handleScalingTriggered(e *events.OrchestrationEvent) {
	decision, _ := e.Data["decision"].(*autoscaling.ScalingDecision)
	if decision == nil {
		return
	}
	title := fmt.Sprintf("Scaling recommended (%s): %s", decision.Action, e.Target)
	if decision.TargetScale > 0 { // 0 when replicas are not counted
		title += fmt.Sprintf(" -> %d", decision.TargetScale)
	}
	publishAndStoreAlert(b.ws, "security_alert", "low", title,
		decision.Reason+" (recommendation only, nothing was scaled)", "autoscaler", "firing")
}

func (b *realtimeEventBridge) handleNodeFailure(e *events.OrchestrationEvent) {
	desc := fmt.Sprintf("Node %s missed %v consecutive heartbeats", e.Target, e.Data["consecutive_failures"])
	if reason, _ := e.Data["reason"].(string); reason != "" {
		desc += ": " + reason
	}
	publishAndStoreAlert(b.ws, "security_alert", "high", fmt.Sprintf("Node unreachable: %s", e.Target), desc, "cluster-heartbeat", "firing")
}

func (b *realtimeEventBridge) handleNodeRecovered(e *events.OrchestrationEvent) {
	publishAndStoreAlert(b.ws, "security_alert", "low", fmt.Sprintf("Node reachable: %s", e.Target),
		fmt.Sprintf("Node %s answers heartbeats again", e.Target), "cluster-heartbeat", "resolved")
}

// --- VMManager -> vm_status / VM-error alerts -------------------------------

// realtimeVMListener publishes vm_status messages and VM-error alerts to the
// VM's organization (and admins) only.
type realtimeVMListener struct {
	ws       *websocketapi.WebSocketHandler
	audience vmAudienceResolver
	mu       sync.Mutex
	last     map[string]string // vmID -> last published status
}

func newRealtimeVMListener(ws *websocketapi.WebSocketHandler) *realtimeVMListener {
	return &realtimeVMListener{ws: ws, last: make(map[string]string)}
}

func (l *realtimeVMListener) OnVMEvent(event core_vm.VMEvent) {
	if event.VM == nil {
		return
	}
	id, status := event.VM.ID(), string(event.VM.State())
	l.mu.Lock()
	previous := l.last[id]
	l.last[id] = status
	l.mu.Unlock()

	aud := l.audience.forVM(event.VM)
	l.ws.PublishVMStatus(websocketapi.VMStatusMessage{ID: id, Name: event.VM.Name(), Status: status, PreviousStatus: previous,
		TenantScoped: aud.tenant, OrganizationID: aud.org})

	if event.Type == core_vm.VMEventError {
		msg := event.Message
		if msg == "" {
			msg = fmt.Sprintf("VM %s reported an error", id)
		}
		publishAlertTo(l.ws, aud, "security_alert", "high", fmt.Sprintf("VM error: %s", event.VM.Name()), msg, "vm-manager", "firing")
	}
}

// --- wiring ------------------------------------------------------------

// wireVMManager finishes realtime wiring that needs the VM manager and DB,
// which aren't constructed yet when initializeCanonicalServices runs. Called
// once from buildCanonicalServer, after vmManager exists.
func (s *canonicalServices) wireVMManager(vmManager *core_vm.VMManager, db *sql.DB, storagePath string) {
	if vmManager == nil {
		return
	}

	s.healingController.SetVMController(&vmHealingController{vmManager: vmManager, supervisor: restartSupervisor})
	s.healingController.SetMigrationTargetSelector(&vmMigrationTargetSelector{
		vmManager:  vmManager,
		candidates: migrationCandidatesFunc(vmManager, storagePath, db),
	})
	s.healingController.SetHealthSource(vmHealthSource(vmManager, restartSupervisor))

	audience := vmAudienceResolver{vmManager: vmManager, db: db}
	bridge := newRealtimeEventBridge(s.websocketHandler, s.orchLogger)
	bridge.vmAudience = audience
	bridgeCtx, bridgeCancel := context.WithCancel(context.Background())
	bridge.subscribe(bridgeCtx, s.eventBus)

	listener := newRealtimeVMListener(s.websocketHandler)
	listener.audience = audience
	vmManager.AddEventListener(listener)

	prevShutdown := s.shutdown
	s.shutdown = func() {
		bridgeCancel()
		vmManager.RemoveEventListener(listener)
		if prevShutdown != nil {
			prevShutdown()
		}
	}
}
