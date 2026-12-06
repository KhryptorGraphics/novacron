package main

import (
	"fmt"
	"net/http"
	"strconv"
)

// listPage reads ?limit= (default def, 1..max) and ?offset= (>= 0) for a
// paged list. ok=false means a 400 naming the accepted range was written.
func listPage(w http.ResponseWriter, r *http.Request, def, max int) (limit, offset int, ok bool) {
	limit = def
	if raw := r.URL.Query().Get("limit"); raw != "" {
		v, err := strconv.Atoi(raw)
		if err != nil || v < 1 || v > max {
			writeJSONError(w, http.StatusBadRequest, fmt.Sprintf("limit must be between 1 and %d", max))
			return 0, 0, false
		}
		limit = v
	}
	if raw := r.URL.Query().Get("offset"); raw != "" {
		v, err := strconv.Atoi(raw)
		if err != nil || v < 0 {
			writeJSONError(w, http.StatusBadRequest, "offset must be a non-negative integer")
			return 0, 0, false
		}
		offset = v
	}
	return limit, offset, true
}

// pageBody adds the paging fields to a list answer; the list key keeps its
// name so older clients still read it. has_more reports another page. Lists
// query limit+1 rows: the extra row only sets has_more.
func pageBody(key string, items interface{}, limit, offset int, hasMore bool) map[string]interface{} {
	return map[string]interface{}{key: items, "limit": limit, "offset": offset, "has_more": hasMore}
}
