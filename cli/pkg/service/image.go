package service

import (
	"context"
	"fmt"
	"net/url"

	"github.com/novacron/cli/pkg/api"
)

// ImageService lists the boot images a node offers.
type ImageService struct {
	client *api.Client
}

// NewImageService creates a new image service
func NewImageService(client *api.Client) *ImageService {
	return &ImageService{client: client}
}

// List returns the images in a node's image directory; an empty nodeID asks
// the node the client talks to.
func (s *ImageService) List(ctx context.Context, nodeID string) ([]api.Image, error) {
	path := "/api/images"
	if nodeID != "" {
		path += "?" + url.Values{"node_id": {nodeID}}.Encode()
	}
	var out struct {
		Images []api.Image `json:"images"`
	}
	if err := s.client.Get(ctx, path, &out); err != nil {
		return nil, fmt.Errorf("failed to list images: %w", err)
	}
	return out.Images, nil
}
