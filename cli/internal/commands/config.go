package commands

import (
	"fmt"
	"io"

	"github.com/novacron/cli/pkg/api"
	"github.com/novacron/cli/pkg/config"
	"github.com/spf13/cobra"
)

// NewConfigCommand creates the config command group
func NewConfigCommand() *cobra.Command {
	cmd := &cobra.Command{
		Use:   "config",
		Short: "Manage the clusters the CLI talks to",
		Long: `Manage the cluster list in ~/.novacron/config.yaml (or the file named by
--config). A cluster is a name for one NovaCron api-server URL; sessions are
stored per cluster by ` + "`novacron login`" + `.`,
	}

	cmd.AddCommand(
		newConfigSetClusterCommand(),
		newConfigUseClusterCommand(),
		newConfigGetClustersCommand(),
		newConfigDeleteClusterCommand(),
		newConfigViewCommand(),
	)
	return cmd
}

func newConfigSetClusterCommand() *cobra.Command {
	var (
		server         string
		insecureVerify bool
	)
	cmd := &cobra.Command{
		Use:   "set-cluster NAME --server URL",
		Short: "Add or update a cluster",
		Args:  cobra.ExactArgs(1),
		RunE: func(cmd *cobra.Command, args []string) error {
			cfg, err := configManager()
			if err != nil {
				return err
			}
			cluster := config.Cluster{Name: args[0], Server: server, Insecure: insecureVerify}
			if existing, err := cfg.Cluster(args[0]); err == nil {
				if server == "" {
					cluster.Server = existing.Server
				}
				if !cmd.Flags().Changed("insecure-skip-verify") {
					cluster.Insecure = existing.Insecure
				}
			}
			if cluster.Server == "" {
				return fmt.Errorf("--server is required for a new cluster")
			}
			if _, err := api.NewClient(cluster.Server); err != nil {
				return err
			}
			if err := cfg.SetCluster(cluster); err != nil {
				return err
			}
			fmt.Fprintf(cmd.OutOrStdout(), "Cluster %s set to %s\n", cluster.Name, cluster.Server)
			return nil
		},
	}
	cmd.Flags().StringVar(&server, "server", "", "API URL (http://host:port or https://host:port)")
	cmd.Flags().BoolVar(&insecureVerify, "insecure-skip-verify", false, "do not verify the server's TLS certificate")
	return cmd
}

func newConfigUseClusterCommand() *cobra.Command {
	return &cobra.Command{
		Use:   "use-cluster NAME",
		Short: "Select the current cluster",
		Args:  cobra.ExactArgs(1),
		RunE: func(cmd *cobra.Command, args []string) error {
			cfg, err := configManager()
			if err != nil {
				return err
			}
			if err := cfg.SetCurrentCluster(args[0]); err != nil {
				return err
			}
			fmt.Fprintf(cmd.OutOrStdout(), "Current cluster is now %s\n", args[0])
			return nil
		},
	}
}

func newConfigGetClustersCommand() *cobra.Command {
	return &cobra.Command{
		Use:   "get-clusters",
		Short: "List the configured clusters",
		Args:  cobra.NoArgs,
		RunE: func(cmd *cobra.Command, args []string) error {
			cfg, err := configManager()
			if err != nil {
				return err
			}
			store := tokenStore(cfg)
			current := cfg.Get().CurrentCluster

			clusters := make([]config.Cluster, 0, len(cfg.Get().Clusters))
			for _, name := range cfg.ClusterNames() {
				clusters = append(clusters, cfg.Get().Clusters[name])
			}
			return printPayload(cmd, clusters, func(w io.Writer) error {
				if len(clusters) == 0 {
					_, err := fmt.Fprintln(w, "No clusters configured: run `novacron config set-cluster NAME --server URL`")
					return err
				}
				tw := newTable(w)
				fmt.Fprintln(tw, "CURRENT\tNAME\tSERVER\tINSECURE\tLOGGED IN")
				for _, c := range clusters {
					mark := ""
					if c.Name == current {
						mark = "*"
					}
					_, sessionErr := store.Load(c.Name)
					fmt.Fprintf(tw, "%s\t%s\t%s\t%s\t%s\n", mark, c.Name, c.Server, yesNo(c.Insecure), yesNo(sessionErr == nil))
				}
				return tw.Flush()
			})
		},
	}
}

func newConfigDeleteClusterCommand() *cobra.Command {
	return &cobra.Command{
		Use:   "delete-cluster NAME",
		Short: "Remove a cluster and its stored session",
		Args:  cobra.ExactArgs(1),
		RunE: func(cmd *cobra.Command, args []string) error {
			cfg, err := configManager()
			if err != nil {
				return err
			}
			if err := cfg.RemoveCluster(args[0]); err != nil {
				return err
			}
			if err := tokenStore(cfg).Delete(args[0]); err != nil {
				return fmt.Errorf("cluster removed, but its stored session was not: %w", err)
			}
			fmt.Fprintf(cmd.OutOrStdout(), "Cluster %s removed\n", args[0])
			return nil
		},
	}
}

func newConfigViewCommand() *cobra.Command {
	return &cobra.Command{
		Use:   "view",
		Short: "Show the configuration file and its contents",
		Args:  cobra.NoArgs,
		RunE: func(cmd *cobra.Command, args []string) error {
			cfg, err := configManager()
			if err != nil {
				return err
			}
			return printPayload(cmd, cfg.Get(), func(w io.Writer) error {
				field(w, "File", cfg.Path())
				field(w, "Current", orDash(cfg.Get().CurrentCluster))
				field(w, "Clusters", fmt.Sprintf("%d", len(cfg.Get().Clusters)))
				return nil
			})
		},
	}
}
