package commands

import (
	"context"
	"fmt"
	"io"

	"github.com/novacron/cli/pkg/api"
	"github.com/novacron/cli/pkg/service"
	"github.com/spf13/cobra"
)

// newImageService builds the image service for the current cluster. It is a
// package variable so tests can point the command at a test server.
var newImageService = func() (*service.ImageService, error) {
	client, err := clusterAPIClient()
	if err != nil {
		return nil, err
	}
	return service.NewImageService(client), nil
}

// NewImagesCommand creates the images command
func NewImagesCommand() *cobra.Command {
	var nodeID string
	cmd := &cobra.Command{
		Use:   "images",
		Short: "List the boot images a node offers",
		Long: `List the images in a node's image directory. 'vm create --image' and
'marketplace order --image' take one of these file names; the image must exist
on the node the VM is placed on.`,
		Args: cobra.NoArgs,
		RunE: func(cmd *cobra.Command, args []string) error {
			svc, err := newImageService()
			if err != nil {
				return err
			}
			ctx, cancel := context.WithTimeout(context.Background(), vmReadTimeout)
			defer cancel()

			images, err := svc.List(ctx, nodeID)
			if err != nil {
				return err
			}
			return printPayload(cmd, images, func(w io.Writer) error {
				return printImages(w, images)
			})
		},
	}
	cmd.Flags().StringVar(&nodeID, "node", "", "fabric node to ask (default: the node the CLI talks to)")
	return cmd
}

func printImages(w io.Writer, images []api.Image) error {
	if len(images) == 0 {
		_, err := fmt.Fprintln(w, "No images found")
		return err
	}
	tw := newTable(w)
	fmt.Fprintln(tw, "NAME\tFORMAT\tSIZE")
	for _, img := range images {
		fmt.Fprintf(tw, "%s\t%s\t%s\n", img.Name, orDash(img.Format), formatBytes(img.SizeBytes))
	}
	return tw.Flush()
}
