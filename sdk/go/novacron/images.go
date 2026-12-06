package novacron

import (
	"context"
	"net/http"
	"net/url"
)

// Image is one boot image in a node's image directory. CreateVMRequest.Image
// and OrderRequest.Image name an image by Name; paths and URLs are refused.
type Image struct {
	Name      string `json:"name"`
	SizeBytes int64  `json:"size_bytes"`
	Format    string `json:"format"`
}

// ListImages returns the images of a fabric node; an empty nodeID asks the
// node the client talks to.
func (c *Client) ListImages(ctx context.Context, nodeID string) ([]Image, error) {
	query := url.Values{}
	if nodeID != "" {
		query.Set("node_id", nodeID)
	}
	var out struct {
		Images []Image `json:"images"`
	}
	_, err := c.do(ctx, http.MethodGet, "/api/images", query, nil, &out, nil)
	return out.Images, err
}
