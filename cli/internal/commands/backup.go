package commands

import (
	"context"
	"fmt"
	"io"
	"time"

	"github.com/novacron/cli/pkg/api"
	"github.com/novacron/cli/pkg/service"
	"github.com/spf13/cobra"
)

// backupTimeout bounds the backup requests. The copy itself runs on the
// server after create answers; restore creates a VM from the file.
const backupTimeout = 3 * time.Minute

// newBackupService builds the backup service for the current cluster. It is a
// package variable so tests can point the commands at a test server.
var newBackupService = func() (*service.BackupService, error) {
	client, err := clusterAPIClient()
	if err != nil {
		return nil, err
	}
	return service.NewBackupService(client), nil
}

// NewBackupCommand creates the backup command group
func NewBackupCommand() *cobra.Command {
	cmd := &cobra.Command{
		Use:     "backup",
		Aliases: []string{"backups"},
		Short:   "Back up and restore KVM guests",
		Long: `Full-disk backups of KVM guests. The guest is paused for the length of the
copy; a restore runs on the node holding the file or, with --node, on another
fabric node the file is streamed to.`,
	}
	cmd.AddCommand(
		newBackupCreateCommand(),
		newBackupListCommand(),
		newBackupGetCommand(),
		newBackupRestoreCommand(),
		newBackupDeleteCommand(),
	)
	return cmd
}

func newBackupCreateCommand() *cobra.Command {
	return &cobra.Command{
		Use:   "create VM_ID",
		Short: "Start a backup of a VM",
		Args:  cobra.ExactArgs(1),
		RunE: func(cmd *cobra.Command, args []string) error {
			svc, err := newBackupService()
			if err != nil {
				return err
			}
			ctx, cancel := context.WithTimeout(context.Background(), backupTimeout)
			defer cancel()

			out, err := svc.Create(ctx, args[0])
			if err != nil {
				return err
			}
			return printPayload(cmd, out, func(w io.Writer) error {
				_, err := fmt.Fprintf(w, "Backup %s started (%s); follow it with `novacron backup get %s`\n", out.BackupID, out.Status, out.BackupID)
				return err
			})
		},
	}
}

func newBackupListCommand() *cobra.Command {
	var vmID string
	cmd := &cobra.Command{
		Use:     "list",
		Aliases: []string{"ls"},
		Short:   "List backups, newest first",
		Args:    cobra.NoArgs,
		RunE: func(cmd *cobra.Command, args []string) error {
			svc, err := newBackupService()
			if err != nil {
				return err
			}
			ctx, cancel := context.WithTimeout(context.Background(), backupTimeout)
			defer cancel()

			backups, truncated, err := svc.List(ctx, vmID)
			if err != nil {
				return err
			}
			// Stderr, so -o json|yaml output stays parseable.
			if truncated {
				fmt.Fprintf(cmd.ErrOrStderr(), "Warning: more backups exist; only the newest %d are listed\n", len(backups))
			}
			return printPayload(cmd, backups, func(w io.Writer) error {
				return printBackups(w, backups)
			})
		},
	}
	cmd.Flags().StringVar(&vmID, "vm", "", "only the backups of this VM")
	return cmd
}

func newBackupGetCommand() *cobra.Command {
	return &cobra.Command{
		Use:   "get BACKUP_ID",
		Short: "Show one backup",
		Args:  cobra.ExactArgs(1),
		RunE: func(cmd *cobra.Command, args []string) error {
			svc, err := newBackupService()
			if err != nil {
				return err
			}
			ctx, cancel := context.WithTimeout(context.Background(), backupTimeout)
			defer cancel()

			b, err := svc.Get(ctx, args[0])
			if err != nil {
				return err
			}
			return printPayload(cmd, b, func(w io.Writer) error {
				field(w, "ID", b.ID)
				field(w, "VM", fmt.Sprintf("%s (%s)", b.VMName, b.VMID))
				field(w, "Node", b.NodeID)
				field(w, "Status", b.Status)
				if b.Error != "" {
					field(w, "Error", b.Error)
				}
				field(w, "Size", formatBytes(b.SizeBytes))
				field(w, "SHA-256", orDash(b.SHA256))
				field(w, "Created", b.CreatedAt)
				field(w, "Completed", orDash(derefString(b.CompletedAt)))
				if b.Path != "" {
					field(w, "Path", b.Path)
				}
				return nil
			})
		},
	}
}

func newBackupRestoreCommand() *cobra.Command {
	var name, nodeID string
	cmd := &cobra.Command{
		Use:   "restore BACKUP_ID --name NAME",
		Short: "Create a new VM from a completed backup",
		Long: `Create a new VM from a completed backup. Without --node the VM is created on
the node holding the backup file; with --node the file is streamed to that node,
checked against its SHA-256 and restored there.`,
		Args: cobra.ExactArgs(1),
		RunE: func(cmd *cobra.Command, args []string) error {
			if name == "" {
				return fmt.Errorf("--name is required")
			}
			svc, err := newBackupService()
			if err != nil {
				return err
			}
			ctx, cancel := context.WithTimeout(context.Background(), backupTimeout)
			defer cancel()

			vm, err := svc.Restore(ctx, args[0], name, nodeID)
			if err != nil {
				return err
			}
			return printPayload(cmd, vm, func(w io.Writer) error {
				printVM(w, vm)
				return nil
			})
		},
	}
	cmd.Flags().StringVar(&name, "name", "", "name of the new VM")
	cmd.Flags().StringVar(&nodeID, "node", "", "restore on this fabric node instead of the one holding the file")
	return cmd
}

func newBackupDeleteCommand() *cobra.Command {
	return &cobra.Command{
		Use:     "delete BACKUP_ID",
		Aliases: []string{"rm"},
		Short:   "Delete a backup's file and record",
		Args:    cobra.ExactArgs(1),
		RunE: func(cmd *cobra.Command, args []string) error {
			svc, err := newBackupService()
			if err != nil {
				return err
			}
			ctx, cancel := context.WithTimeout(context.Background(), backupTimeout)
			defer cancel()

			if err := svc.Delete(ctx, args[0]); err != nil {
				return err
			}
			fmt.Fprintf(cmd.OutOrStdout(), "Backup %s deleted\n", args[0])
			return nil
		},
	}
}

func printBackups(w io.Writer, backups []api.VMBackup) error {
	if len(backups) == 0 {
		_, err := fmt.Fprintln(w, "No backups found")
		return err
	}
	tw := newTable(w)
	fmt.Fprintln(tw, "ID\tVM\tNODE\tSTATUS\tSIZE\tCREATED")
	for _, b := range backups {
		fmt.Fprintf(tw, "%s\t%s\t%s\t%s\t%s\t%s\n", b.ID, b.VMName, b.NodeID, b.Status, formatBytes(b.SizeBytes), b.CreatedAt)
	}
	return tw.Flush()
}
