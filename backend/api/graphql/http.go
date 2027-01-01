package graphql

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"net/http"
	"strings"
)

type requestEnvelope struct {
	Query         string                 `json:"query"`
	Variables     map[string]interface{} `json:"variables"`
	OperationName string                 `json:"operationName"`
}

type responseEnvelope struct {
	Data   map[string]interface{} `json:"data,omitempty"`
	Errors []map[string]string    `json:"errors,omitempty"`
}

// Request bounds. The volume API answers one small operation per request, so
// anything larger than these is refused before it is parsed.
const (
	maxRequestBytes   = 64 << 10 // whole request body
	maxQueryBytes     = 8 << 10  // the query document
	maxSelectionDepth = 8        // nesting of { } in the query document

	defaultPageSize = 50
	maxPageSize     = 100
	maxPage         = 1_000_000

	maxVolumeNameLength = 128
	maxVolumeSizeGiB    = 16 << 10 // 16 TiB
)

// NewVolumeHTTPHandler serves the volume API. Volumes carry no organization,
// so the whole API is limited to admins (role admin or super-admin on the
// request context, as set by the server's auth middleware).
func NewVolumeHTTPHandler(resolver *Resolver) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			w.Header().Set("Allow", http.MethodPost)
			writeGraphQLError(w, http.StatusMethodNotAllowed, "only POST is supported")
			return
		}
		if !callerIsAdmin(r.Context()) {
			writeGraphQLError(w, http.StatusForbidden, "the volume API is limited to administrators")
			return
		}

		request, status, err := readRequest(w, r)
		if err != nil {
			writeGraphQLError(w, status, err.Error())
			return
		}

		data, err := executeVolumeOperation(r.Context(), resolver, request)
		if err != nil {
			writeGraphQLError(w, http.StatusBadRequest, err.Error())
			return
		}

		writeGraphQLResponse(w, http.StatusOK, responseEnvelope{Data: data})
	})
}

// callerIsAdmin reads the role claims the auth middleware puts on the
// request context ("role" string, optional "roles" list).
func callerIsAdmin(ctx context.Context) bool {
	isAdmin := func(role string) bool {
		role = strings.TrimSpace(role)
		return role == "admin" || role == "super-admin"
	}
	if role, _ := ctx.Value("role").(string); isAdmin(role) {
		return true
	}
	roles, _ := ctx.Value("roles").([]string)
	for _, role := range roles {
		if isAdmin(role) {
			return true
		}
	}
	return false
}

// readRequest decodes one bounded request envelope: the body is capped,
// batched (array) requests are refused, and the query document is bounded in
// size and selection depth.
func readRequest(w http.ResponseWriter, r *http.Request) (requestEnvelope, int, error) {
	var request requestEnvelope
	raw, err := io.ReadAll(http.MaxBytesReader(w, r.Body, maxRequestBytes))
	if err != nil {
		var tooLarge *http.MaxBytesError
		if errors.As(err, &tooLarge) {
			return request, http.StatusRequestEntityTooLarge, fmt.Errorf("request body exceeds %d bytes", maxRequestBytes)
		}
		return request, http.StatusBadRequest, fmt.Errorf("invalid GraphQL request body")
	}
	if trimmed := bytes.TrimSpace(raw); len(trimmed) > 0 && trimmed[0] == '[' {
		return request, http.StatusBadRequest, fmt.Errorf("batched GraphQL requests are not supported")
	}
	if err := json.Unmarshal(raw, &request); err != nil {
		return request, http.StatusBadRequest, fmt.Errorf("invalid GraphQL request body")
	}
	if len(request.Query) > maxQueryBytes {
		return request, http.StatusBadRequest, fmt.Errorf("query exceeds %d bytes", maxQueryBytes)
	}
	if selectionDepth(request.Query) > maxSelectionDepth {
		return request, http.StatusBadRequest, fmt.Errorf("query nesting exceeds depth %d", maxSelectionDepth)
	}
	return request, http.StatusOK, nil
}

// selectionDepth is the deepest nesting of selection sets ({ }) in a query
// document, ignoring braces inside string literals and comments.
func selectionDepth(query string) int {
	depth, deepest := 0, 0
	inString, inComment := false, false
	for i := 0; i < len(query); i++ {
		c := query[i]
		switch {
		case inComment:
			if c == '\n' {
				inComment = false
			}
		case inString:
			if c == '\\' {
				i++
			} else if c == '"' {
				inString = false
			}
		case c == '#':
			inComment = true
		case c == '"':
			inString = true
		case c == '{':
			depth++
			if depth > deepest {
				deepest = depth
			}
		case c == '}':
			if depth > 0 {
				depth--
			}
		}
	}
	return deepest
}

func executeVolumeOperation(ctx context.Context, resolver *Resolver, request requestEnvelope) (map[string]interface{}, error) {
	query := strings.TrimSpace(request.Query)
	switch {
	case strings.Contains(query, "createVolume"):
		inputValue, ok := request.Variables["input"].(map[string]interface{})
		if !ok {
			return nil, fmt.Errorf("createVolume requires variables.input")
		}

		input, err := decodeCreateVolumeInput(inputValue)
		if err != nil {
			return nil, err
		}

		volume, err := resolver.CreateVolume(ctx, struct{ Input CreateVolumeInput }{Input: input})
		if err != nil {
			return nil, err
		}
		return map[string]interface{}{"createVolume": volume}, nil

	case strings.Contains(query, "changeVolumeTier"):
		id, _ := request.Variables["id"].(string)
		tier, _ := request.Variables["tier"].(string)
		if strings.TrimSpace(id) == "" || strings.TrimSpace(tier) == "" {
			return nil, fmt.Errorf("changeVolumeTier requires variables.id and variables.tier")
		}

		volume, err := resolver.ChangeVolumeTier(ctx, struct {
			ID   string
			Tier string
		}{ID: id, Tier: tier})
		if err != nil {
			return nil, err
		}
		return map[string]interface{}{"changeVolumeTier": volume}, nil

	case strings.Contains(query, "deleteVolume"):
		id, _ := request.Variables["id"].(string)
		if strings.TrimSpace(id) == "" {
			return nil, fmt.Errorf("deleteVolume requires variables.id")
		}

		deleted, err := resolver.DeleteVolume(ctx, struct{ ID string }{ID: id})
		if err != nil {
			return nil, err
		}
		return map[string]interface{}{"deleteVolume": deleted}, nil

	case strings.Contains(query, "volumes"):
		var pagination *PaginationInput
		if rawPagination, ok := request.Variables["pagination"].(map[string]interface{}); ok {
			decodedPagination, err := decodePaginationInput(rawPagination)
			if err != nil {
				return nil, err
			}
			pagination = decodedPagination
		}

		volumes, err := resolver.Volumes(ctx, struct{ Pagination *PaginationInput }{Pagination: pagination})
		if err != nil {
			return nil, err
		}
		return map[string]interface{}{"volumes": volumes}, nil

	default:
		return nil, fmt.Errorf("unsupported GraphQL operation on canonical backend")
	}
}

// boundedInt converts a JSON number to an int when it is integral and within
// [min, max]; the range check happens on the float, before any conversion
// could overflow.
func boundedInt(v float64, min, max int) (int, bool) {
	if math.IsNaN(v) || math.IsInf(v, 0) || v != math.Trunc(v) || v < float64(min) || v > float64(max) {
		return 0, false
	}
	return int(v), true
}

func decodeCreateVolumeInput(raw map[string]interface{}) (CreateVolumeInput, error) {
	input := CreateVolumeInput{}

	name, _ := raw["name"].(string)
	tier, _ := raw["tier"].(string)
	name = strings.TrimSpace(name)
	if name == "" {
		return input, fmt.Errorf("createVolume input.name is required")
	}
	if len(name) > maxVolumeNameLength {
		return input, fmt.Errorf("createVolume input.name must be at most %d characters", maxVolumeNameLength)
	}
	if strings.TrimSpace(tier) == "" {
		return input, fmt.Errorf("createVolume input.tier is required")
	}

	sizeFloat, _ := raw["size"].(float64)
	size, ok := boundedInt(sizeFloat, 1, maxVolumeSizeGiB)
	if !ok {
		return input, fmt.Errorf("createVolume input.size must be a whole number of GiB between 1 and %d", maxVolumeSizeGiB)
	}

	if vmID, ok := raw["vmId"]; ok && vmID != nil && vmID != "" {
		return input, fmt.Errorf("createVolume input.vmId is not supported: volumes are not attached to VMs")
	}

	input.Name = name
	input.Size = size
	input.Tier = tier

	return input, nil
}

// decodePaginationInput reads a 1-based page (default 1, at most maxPage) and
// a page size (default defaultPageSize, at most maxPageSize).
func decodePaginationInput(raw map[string]interface{}) (*PaginationInput, error) {
	pagination := &PaginationInput{Page: 1, PageSize: defaultPageSize}

	if pageValue, present := raw["page"]; present && pageValue != nil {
		f, _ := pageValue.(float64)
		page, ok := boundedInt(f, 1, maxPage)
		if !ok {
			return nil, fmt.Errorf("pagination.page must be a whole number between 1 and %d", maxPage)
		}
		pagination.Page = page
	}
	if pageSizeValue, present := raw["pageSize"]; present && pageSizeValue != nil {
		f, _ := pageSizeValue.(float64)
		pageSize, ok := boundedInt(f, 1, maxPageSize)
		if !ok {
			return nil, fmt.Errorf("pagination.pageSize must be a whole number between 1 and %d", maxPageSize)
		}
		pagination.PageSize = pageSize
	}

	return pagination, nil
}

func writeGraphQLError(w http.ResponseWriter, status int, message string) {
	writeGraphQLResponse(w, status, responseEnvelope{Errors: []map[string]string{{"message": message}}})
}

func writeGraphQLResponse(w http.ResponseWriter, status int, payload responseEnvelope) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(payload)
}
