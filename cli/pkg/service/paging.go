package service

import (
	"context"
	"encoding/json"
	"fmt"
	"net/url"
	"strconv"

	"github.com/novacron/cli/pkg/api"
)

// Largest page each paged list accepts (?limit= above it answers 400).
const (
	vmPageLimit   = 1000
	listPageLimit = 500
)

// listAll walks a paged list ({key: [...], "limit", "offset", "has_more"})
// from offset 0 until has_more is false or a page comes back empty, and
// returns every item in server order.
func listAll[T any](ctx context.Context, client *api.Client, path string, query url.Values, key string, limit int) ([]T, error) {
	q := url.Values{}
	for k, vs := range query {
		q[k] = vs
	}
	q.Set("limit", strconv.Itoa(limit))

	all := []T{}
	for {
		q.Set("offset", strconv.Itoa(len(all)))
		var page map[string]json.RawMessage
		if err := client.Get(ctx, path+"?"+q.Encode(), &page); err != nil {
			return nil, err
		}
		var items []T
		if raw, ok := page[key]; ok {
			if err := json.Unmarshal(raw, &items); err != nil {
				return nil, fmt.Errorf("failed to decode %s: %w", key, err)
			}
		}
		var hasMore bool
		if raw, ok := page["has_more"]; ok {
			if err := json.Unmarshal(raw, &hasMore); err != nil {
				return nil, fmt.Errorf("failed to decode has_more: %w", err)
			}
		}
		all = append(all, items...)
		if !hasMore || len(items) == 0 {
			return all, nil
		}
	}
}
