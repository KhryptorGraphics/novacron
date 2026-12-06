package main

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"testing"
	"time"

	"github.com/gorilla/mux"
)

func ackRequest(t *testing.T, store *alertStore, id, role string) *httptest.ResponseRecorder {
	t.Helper()
	router := mux.NewRouter()
	router.Handle("/monitoring/alerts/{id}/acknowledge", acknowledgeAlertHandler(store)).Methods(http.MethodPost)
	req := httptest.NewRequest(http.MethodPost, "/monitoring/alerts/"+id+"/acknowledge", nil)
	ctx := context.WithValue(req.Context(), "role", role)
	ctx = context.WithValue(ctx, "user_id", "user-7")
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, req.WithContext(ctx))
	return rec
}

func TestAcknowledgeAlertHandler(t *testing.T) {
	store := newAlertStore(10)
	// A tenant alert of the unattributed scope, which ackRequest's claim-less
	// callers share.
	stored := store.add(storedAlert{Type: "security_alert", Data: map[string]interface{}{"title": "t"}, Timestamp: time.Now(), audience: alertAudience{tenant: true}})
	if stored.ID == "" {
		t.Fatal("add did not assign an id")
	}

	if rec := ackRequest(t, store, stored.ID, "viewer"); rec.Code != http.StatusForbidden {
		t.Fatalf("viewer: status %d, want 403", rec.Code)
	}
	if store.list()[0].Acknowledged {
		t.Fatal("viewer request acknowledged the alert")
	}

	if rec := ackRequest(t, store, "no-such-alert", "operator"); rec.Code != http.StatusNotFound {
		t.Fatalf("unknown id: status %d, want 404", rec.Code)
	}

	rec := ackRequest(t, store, stored.ID, "operator")
	if rec.Code != http.StatusOK {
		t.Fatalf("operator: status %d body %s, want 200", rec.Code, rec.Body)
	}
	var got storedAlert
	if err := json.Unmarshal(rec.Body.Bytes(), &got); err != nil {
		t.Fatal(err)
	}
	if got.ID != stored.ID || !got.Acknowledged || got.AcknowledgedBy != "user-7" || got.AcknowledgedAt == nil {
		t.Fatalf("answer %+v, want the alert acknowledged by user-7", got)
	}
	listed := store.list()[0]
	if !listed.Acknowledged || listed.AcknowledgedBy != "user-7" {
		t.Fatalf("listed alert %+v not acknowledged", listed)
	}

	// A second acknowledgement keeps the first one's time.
	first := *got.AcknowledgedAt
	rec = ackRequest(t, store, stored.ID, "admin")
	if rec.Code != http.StatusOK {
		t.Fatalf("repeat: status %d", rec.Code)
	}
	if err := json.Unmarshal(rec.Body.Bytes(), &got); err != nil {
		t.Fatal(err)
	}
	if !got.AcknowledgedAt.Equal(first) {
		t.Errorf("repeat changed acknowledged_at from %v to %v", first, got.AcknowledgedAt)
	}
}
