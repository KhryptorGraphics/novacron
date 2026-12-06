package commands

import (
	"github.com/sirupsen/logrus"
	"github.com/spf13/cobra"
	"github.com/spf13/viper"
)

var (
	cfgFile      string
	verbose      bool
	outputFormat string
	clusterName  string
	insecure     bool
)

// NewRootCommand creates the root command
func NewRootCommand(version, gitCommit, buildDate string) *cobra.Command {
	rootCmd := &cobra.Command{
		Use:   "novacron",
		Short: "NovaCron CLI: manage VMs, the compute fabric and the marketplace",
		Long: `novacron talks to a NovaCron api-server: virtual machines and their backups,
fabric jobs, transfers, usage and invoices, and the capacity marketplace.

Start with:
  novacron login --cluster prod --server http://host:8090 --user you@example.com`,
		// main prints the error once; a failing command is not a usage error.
		SilenceUsage:  true,
		SilenceErrors: true,
		PersistentPreRun: func(cmd *cobra.Command, args []string) {
			if verbose {
				logrus.SetLevel(logrus.DebugLevel)
			}
		},
	}

	flags := rootCmd.PersistentFlags()
	flags.StringVar(&cfgFile, "config", "", "config file (default $HOME/.novacron/config.yaml; sessions are kept in tokens.json beside it)")
	flags.BoolVarP(&verbose, "verbose", "v", false, "verbose logging")
	flags.StringVarP(&outputFormat, "output", "o", "table", "output format: table, json or yaml")
	flags.StringVarP(&clusterName, "cluster", "c", "", "cluster to use instead of the current one")
	flags.BoolVar(&insecure, "insecure", false, "skip TLS certificate verification")

	// NOVACRON_OUTPUT sets the default output format.
	viper.SetEnvPrefix("NOVACRON")
	viper.AutomaticEnv()
	_ = viper.BindPFlag("output", flags.Lookup("output"))

	rootCmd.AddCommand(
		NewVersionCommand(version, gitCommit, buildDate),
		NewLoginCommand(),
		NewLogoutCommand(),
		NewWhoamiCommand(),
		NewConfigCommand(),
		NewVMCommand(),
		NewBackupCommand(),
		NewImagesCommand(),
		NewFabricCommand(),
		NewMarketplaceCommand(),
	)

	return rootCmd
}
