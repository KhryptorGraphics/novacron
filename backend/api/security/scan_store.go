package handlers

import (
	"context"
	"database/sql"
	"encoding/json"
	"errors"
	"fmt"
	"path/filepath"
	"slices"
	"strings"
	"sync"
)

// scanHistoryLimit bounds the newest scan records listed.
const scanHistoryLimit = 100

var errScanNotFound = errors.New("scan not found")

// scanStore keeps vulnerability scan records.
type scanStore interface {
	// save inserts record, or replaces the outcome of the record with its id.
	save(ctx context.Context, record scanRecord) error
	// get returns errScanNotFound for an unknown id.
	get(ctx context.Context, scanID string) (*scanRecord, error)
	// history returns the newest limit records, newest first.
	history(ctx context.Context, limit int) ([]*scanRecord, error)
	// completed returns, newest first, at least the newest completed scan of
	// each combination of targets and scan types.
	completed(ctx context.Context) ([]*scanRecord, error)
	// failInterrupted fails the scans a previous process left running.
	failInterrupted(ctx context.Context) (int64, error)
}

// WithScanHistory keeps scan records in security_scans (migration 000028) as
// nodeID's, so the history and compliance posture survive restarts.
func (h *SecurityHandlers) WithScanHistory(db *sql.DB, nodeID string) *SecurityHandlers {
	h.scans = &postgresScanStore{db: db, nodeID: nodeID}
	return h
}

// FailInterruptedScans marks the scans a previous process left running failed.
func (h *SecurityHandlers) FailInterruptedScans(ctx context.Context) (int64, error) {
	return h.scans.failInterrupted(ctx)
}

// currentScans returns the completed scans holding only their current findings,
// newest first: what threats, vulnerabilities and compliance rate.
func (h *SecurityHandlers) currentScans(ctx context.Context) ([]*scanRecord, error) {
	records, err := h.scans.completed(ctx)
	if err != nil {
		return nil, err
	}
	return currentPosture(records), nil
}

// currentThreats lists the current critical and high findings, newest first.
func (h *SecurityHandlers) currentThreats(ctx context.Context, limit int) ([]SecurityThreat, error) {
	records, err := h.currentScans(ctx)
	if err != nil {
		return nil, err
	}
	return threatsFrom(records, limit), nil
}

// currentPosture keeps, of each completed scan in records (newest first), the
// findings no newer scan of the same target and types has replaced, listing a
// finding that overlapping targets both report only once.
func currentPosture(records []*scanRecord) []*scanRecord {
	covered := make(map[[2]string]bool)  // {scan type, target} scanned since
	reported := make(map[[2]string]bool) // {path, title} already listed
	current := make([]*scanRecord, 0, len(records))
	for _, record := range records {
		if record.Status != "completed" || record.Results == nil {
			continue
		}
		findings := make([]SecurityFinding, 0, len(record.Results.Findings))
		for _, finding := range record.Results.Findings {
			key := [2]string{finding.Target, finding.Title}
			if !reported[key] && !replaced(covered, record, finding) {
				reported[key] = true
				findings = append(findings, finding)
			}
		}
		for _, target := range record.Targets {
			for _, scanType := range record.ScanTypes {
				covered[[2]string{string(scanType), target}] = true
			}
		}
		results := *record.Results
		results.Findings = findings
		kept := *record
		kept.Results = &results
		current = append(current, &kept)
	}
	return current
}

// replaced reports whether newer scans of finding's target covered every type
// of record that could have produced it.
func replaced(covered map[[2]string]bool, record *scanRecord, finding SecurityFinding) bool {
	scanTypes := record.ScanTypes
	if category := ScanType(finding.Category); slices.Contains(scanTypes, category) {
		scanTypes = []ScanType{category}
	}
	target := targetContaining(record.Targets, finding.Target)
	return !slices.ContainsFunc(scanTypes, func(scanType ScanType) bool {
		return !covered[[2]string{string(scanType), target}]
	})
}

// targetContaining is the longest of the clean targets that holds path.
func targetContaining(targets []string, path string) string {
	found := ""
	for _, target := range targets {
		prefix := strings.TrimSuffix(target, string(filepath.Separator)) + string(filepath.Separator)
		if (path == target || strings.HasPrefix(path, prefix)) && len(target) > len(found) {
			found = target
		}
	}
	return found
}

func newestScanFirst(a, b *scanRecord) int { return b.StartedAt.Compare(a.StartedAt) }

// memoryScanStore keeps scans for the life of the process, for handlers built
// without a database.
type memoryScanStore struct {
	mu      sync.RWMutex
	records map[string]scanRecord
}

func newMemoryScanStore() *memoryScanStore {
	return &memoryScanStore{records: make(map[string]scanRecord)}
}

func (s *memoryScanStore) save(_ context.Context, record scanRecord) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.records[record.ScanID] = record
	return nil
}

func (s *memoryScanStore) get(_ context.Context, scanID string) (*scanRecord, error) {
	s.mu.RLock()
	defer s.mu.RUnlock()
	record, ok := s.records[scanID]
	if !ok {
		return nil, errScanNotFound
	}
	return &record, nil
}

func (s *memoryScanStore) history(_ context.Context, limit int) ([]*scanRecord, error) {
	records := s.list(func(scanRecord) bool { return true })
	return records[:min(limit, len(records))], nil
}

func (s *memoryScanStore) completed(context.Context) ([]*scanRecord, error) {
	return s.list(func(record scanRecord) bool { return record.Status == "completed" }), nil
}

// A new process holds no scans of an earlier one.
func (s *memoryScanStore) failInterrupted(context.Context) (int64, error) { return 0, nil }

// list returns copies of the records keep accepts, newest first.
func (s *memoryScanStore) list(keep func(scanRecord) bool) []*scanRecord {
	s.mu.RLock()
	defer s.mu.RUnlock()
	records := make([]*scanRecord, 0, len(s.records))
	for _, record := range s.records {
		if keep(record) {
			records = append(records, &record)
		}
	}
	slices.SortFunc(records, newestScanFirst)
	return records
}

// postgresScanStore keeps this node's scans in security_scans.
type postgresScanStore struct {
	db     *sql.DB
	nodeID string
}

const scanColumns = `id, status, targets, scan_types, results, error, started_at, completed_at`

func (s *postgresScanStore) save(ctx context.Context, record scanRecord) error {
	targets, err := json.Marshal(record.Targets)
	if err != nil {
		return err
	}
	scanTypes, err := json.Marshal(record.ScanTypes)
	if err != nil {
		return err
	}
	var results any // NULL until the scan completes
	if record.Results != nil {
		if results, err = json.Marshal(record.Results); err != nil {
			return err
		}
	}
	_, err = s.db.ExecContext(ctx, `
		INSERT INTO security_scans (id, node_id, status, targets, scan_types, results, error, started_at, completed_at)
		VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9)
		ON CONFLICT (id) DO UPDATE SET status = EXCLUDED.status, results = EXCLUDED.results,
			error = EXCLUDED.error, completed_at = EXCLUDED.completed_at`,
		record.ScanID, s.nodeID, record.Status, targets, scanTypes, results, record.Error, record.StartedAt, record.CompletedAt)
	return err
}

func (s *postgresScanStore) get(ctx context.Context, scanID string) (*scanRecord, error) {
	records, err := s.query(ctx, `SELECT `+scanColumns+` FROM security_scans WHERE id = $1 AND node_id = $2`, scanID, s.nodeID)
	if err != nil {
		return nil, err
	}
	if len(records) == 0 {
		return nil, errScanNotFound
	}
	return records[0], nil
}

func (s *postgresScanStore) history(ctx context.Context, limit int) ([]*scanRecord, error) {
	return s.query(ctx, `SELECT `+scanColumns+` FROM security_scans WHERE node_id = $1 ORDER BY started_at DESC LIMIT $2`, s.nodeID, limit)
}

func (s *postgresScanStore) completed(ctx context.Context) ([]*scanRecord, error) {
	records, err := s.query(ctx, `
		SELECT DISTINCT ON (targets, scan_types) `+scanColumns+`
		FROM security_scans WHERE node_id = $1 AND status = 'completed'
		ORDER BY targets, scan_types, started_at DESC`, s.nodeID)
	slices.SortFunc(records, newestScanFirst)
	return records, err
}

func (s *postgresScanStore) failInterrupted(ctx context.Context) (int64, error) {
	result, err := s.db.ExecContext(ctx, `
		UPDATE security_scans SET status = 'failed', error = 'interrupted by restart', completed_at = NOW()
		WHERE node_id = $1 AND status = 'started'`, s.nodeID)
	if err != nil {
		return 0, err
	}
	return result.RowsAffected()
}

func (s *postgresScanStore) query(ctx context.Context, query string, args ...any) ([]*scanRecord, error) {
	rows, err := s.db.QueryContext(ctx, query, args...)
	if err != nil {
		return nil, err
	}
	defer rows.Close()

	records := []*scanRecord{}
	for rows.Next() {
		record := &scanRecord{}
		var targets, scanTypes, results []byte
		if err := rows.Scan(&record.ScanID, &record.Status, &targets, &scanTypes, &results,
			&record.Error, &record.StartedAt, &record.CompletedAt); err != nil {
			return nil, err
		}
		err := errors.Join(json.Unmarshal(targets, &record.Targets), json.Unmarshal(scanTypes, &record.ScanTypes))
		if results != nil {
			err = errors.Join(err, json.Unmarshal(results, &record.Results))
		}
		if err != nil {
			return nil, fmt.Errorf("decode scan %s: %w", record.ScanID, err)
		}
		record.StartedAt = record.StartedAt.UTC()
		if record.CompletedAt != nil {
			*record.CompletedAt = record.CompletedAt.UTC()
		}
		records = append(records, record)
	}
	return records, rows.Err()
}
