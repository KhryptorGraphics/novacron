package commands

import (
	"context"
	"errors"
	"fmt"
	"io"
	"time"

	"github.com/novacron/cli/pkg/api"
	"github.com/novacron/cli/pkg/service"
	"github.com/spf13/cobra"
)

// VM request budgets. Creating a VM can copy a multi-hundred-megabyte image
// and dispatch to a peer; a live migration waits for the move to finish.
const (
	vmReadTimeout    = 30 * time.Second
	vmCreateTimeout  = 3 * time.Minute
	vmActionTimeout  = 2 * time.Minute
	vmMigrateTimeout = 10 * time.Minute
)

// newVMService builds the VM service for the current cluster. It is a package
// variable so tests can point the commands at a test server.
var newVMService = func() (*service.VMService, error) {
	client, err := clusterAPIClient()
	if err != nil {
		return nil, err
	}
	return service.NewVMService(client), nil
}

// NewVMCommand creates the vm command group
func NewVMCommand() *cobra.Command {
	cmd := &cobra.Command{
		Use:     "vm",
		Aliases: []string{"vms"},
		Short:   "Manage virtual machines",
		Long: `Create, inspect, power and migrate virtual machines. VMs are scoped to your
organization: a VM outside it is reported as not found.`,
	}

	cmd.AddCommand(
		newVMListCommand(),
		newVMGetCommand(),
		newVMCreateCommand(),
		newVMDeleteCommand(),
		newVMMigrateCommand(),
		newVMMetricsCommand(),
	)
	for _, action := range []struct{ name, short string }{
		{"start", "Start a VM"},
		{"stop", "Stop a VM"},
		{"pause", "Pause a running VM"},
		{"resume", "Resume a paused VM"},
		{"restart", "Restart a VM"},
	} {
		cmd.AddCommand(newVMActionCommand(action.name, action.short))
	}
	return cmd
}

func newVMListCommand() *cobra.Command {
	return &cobra.Command{
		Use:     "list",
		Aliases: []string{"ls"},
		Short:   "List VMs, newest first",
		Args:    cobra.NoArgs,
		RunE: func(cmd *cobra.Command, args []string) error {
			svc, err := newVMService()
			if err != nil {
				return err
			}
			ctx, cancel := context.WithTimeout(context.Background(), vmReadTimeout)
			defer cancel()

			vms, err := svc.List(ctx)
			if err != nil {
				return err
			}
			return printPayload(cmd, vms, func(w io.Writer) error {
				return printVMs(w, vms)
			})
		},
	}
}

func newVMGetCommand() *cobra.Command {
	return &cobra.Command{
		Use:   "get VM_ID",
		Short: "Show one VM",
		Args:  cobra.ExactArgs(1),
		RunE: func(cmd *cobra.Command, args []string) error {
			svc, err := newVMService()
			if err != nil {
				return err
			}
			ctx, cancel := context.WithTimeout(context.Background(), vmReadTimeout)
			defer cancel()

			vm, err := svc.Get(ctx, args[0])
			if err != nil {
				return err
			}
			return printPayload(cmd, vm, func(w io.Writer) error {
				printVM(w, vm)
				return nil
			})
		},
	}
}

func newVMCreateCommand() *cobra.Command {
	var req api.VMCreateRequest
	cmd := &cobra.Command{
		Use:   "create NAME",
		Short: "Create a KVM guest (start it with 'vm start')",
		Long: `Create a VM. The cluster scheduler picks the node unless --node is given.
--image is the file name of an image in the target node's image directory
(list them with ` + "`novacron images --node NODE`" + `); paths and URLs are refused.
--pci-device passes a host PCI device through to the guest: admins only, and the
BDF must be in the hosting node's NOVACRON_PCI_ALLOWLIST. Without --node such a
VM is placed on the node the CLI talks to.
Creating, powering and deleting VMs needs the operator role or above.`,
		Args: cobra.ExactArgs(1),
		RunE: func(cmd *cobra.Command, args []string) error {
			req.Name = args[0]
			if err := validateVMCreate(req); err != nil {
				return err
			}
			svc, err := newVMService()
			if err != nil {
				return err
			}
			ctx, cancel := context.WithTimeout(context.Background(), vmCreateTimeout)
			defer cancel()

			vm, err := svc.Create(ctx, req)
			if err != nil {
				return err
			}
			return printPayload(cmd, vm, func(w io.Writer) error {
				printVM(w, vm)
				return nil
			})
		},
	}
	cmd.Flags().IntVar(&req.VCPUs, "vcpus", 1, "virtual CPUs")
	cmd.Flags().IntVar(&req.MemoryMB, "memory-mb", 512, "memory in MiB")
	cmd.Flags().IntVar(&req.DiskSizeGB, "disk-gb", 0, "disk size in GiB (0: the image's size)")
	cmd.Flags().StringVar(&req.Image, "image", "", "file name of an image on the target node, as listed by 'novacron images' (empty: a blank disk)")
	cmd.Flags().StringVar(&req.NodeID, "node", "", "place on this fabric node instead of letting the scheduler choose")
	cmd.Flags().StringVar(&req.NetworkID, "network", "", "bridge the primary NIC onto this catalog network (places the VM locally)")
	cmd.Flags().StringSliceVar(&req.PCIDevices, "pci-device", nil, "pass a host PCI device through by BDF, e.g. 0000:01:00.0 (repeatable, admins only)")
	return cmd
}

// validateVMCreate rejects values the server would refuse, before a request.
func validateVMCreate(req api.VMCreateRequest) error {
	switch {
	case req.Name == "":
		return errors.New("a VM name is required")
	case req.VCPUs < 1:
		return errors.New("--vcpus must be at least 1")
	case req.MemoryMB < 64:
		return errors.New("--memory-mb must be at least 64")
	case req.DiskSizeGB < 0:
		return errors.New("--disk-gb cannot be negative")
	}
	return nil
}

func newVMDeleteCommand() *cobra.Command {
	return &cobra.Command{
		Use:     "delete VM_ID",
		Aliases: []string{"rm"},
		Short:   "Delete a VM and its disk",
		Args:    cobra.ExactArgs(1),
		RunE: func(cmd *cobra.Command, args []string) error {
			svc, err := newVMService()
			if err != nil {
				return err
			}
			ctx, cancel := context.WithTimeout(context.Background(), vmActionTimeout)
			defer cancel()

			if err := svc.Delete(ctx, args[0]); err != nil {
				return err
			}
			fmt.Fprintf(cmd.OutOrStdout(), "VM %s deleted\n", args[0])
			return nil
		},
	}
}

func newVMActionCommand(action, short string) *cobra.Command {
	return &cobra.Command{
		Use:   action + " VM_ID",
		Short: short,
		Args:  cobra.ExactArgs(1),
		RunE: func(cmd *cobra.Command, args []string) error {
			svc, err := newVMService()
			if err != nil {
				return err
			}
			ctx, cancel := context.WithTimeout(context.Background(), vmActionTimeout)
			defer cancel()

			out, err := svc.Action(ctx, args[0], action)
			if err != nil {
				return err
			}
			return printPayload(cmd, out, func(w io.Writer) error {
				_, err := fmt.Fprintf(w, "VM %s is %s\n", out.ID, out.State)
				return err
			})
		},
	}
}

func newVMMigrateCommand() *cobra.Command {
	var req api.VMMigrateRequest
	cmd := &cobra.Command{
		Use:   "migrate VM_ID --to NODE",
		Short: "Move a VM to another fabric node",
		Long: `Move a VM to another fabric node and wait for the move to finish. A running
guest is migrated live; the server warns when the target's CPU architecture
differs from the source's.`,
		Args: cobra.ExactArgs(1),
		RunE: func(cmd *cobra.Command, args []string) error {
			if req.TargetNode == "" {
				return errors.New("--to is required")
			}
			svc, err := newVMService()
			if err != nil {
				return err
			}
			ctx, cancel := context.WithTimeout(context.Background(), vmMigrateTimeout)
			defer cancel()

			out, err := svc.Migrate(ctx, args[0], req)
			if err != nil {
				return err
			}
			return printPayload(cmd, out, func(w io.Writer) error {
				fmt.Fprintf(w, "VM %s migrated to %s\n", out.ID, out.NodeID)
				for _, warning := range out.Warnings {
					fmt.Fprintf(w, "warning: %s\n", warning)
				}
				return nil
			})
		},
	}
	cmd.Flags().StringVar(&req.TargetNode, "to", "", "target fabric node id")
	cmd.Flags().StringVar(&req.MigrationType, "type", "", "migration type passed to the server (default live)")
	return cmd
}

func newVMMetricsCommand() *cobra.Command {
	return &cobra.Command{
		Use:   "metrics VM_ID",
		Short: "Show a VM's latest recorded CPU and memory usage",
		Args:  cobra.ExactArgs(1),
		RunE: func(cmd *cobra.Command, args []string) error {
			svc, err := newVMService()
			if err != nil {
				return err
			}
			ctx, cancel := context.WithTimeout(context.Background(), vmReadTimeout)
			defer cancel()

			m, err := svc.Metrics(ctx, args[0])
			if err != nil {
				return err
			}
			if m == nil {
				fmt.Fprintf(cmd.OutOrStdout(), "No metrics recorded for VM %s yet\n", args[0])
				return nil
			}
			return printPayload(cmd, m, func(w io.Writer) error {
				field(w, "VM", m.ID)
				field(w, "CPU", fmt.Sprintf("%.1f%%", m.CPUUsage))
				field(w, "Memory", fmt.Sprintf("%.1f%%", m.MemoryUsage))
				return nil
			})
		},
	}
}

func printVMs(w io.Writer, vms []api.VM) error {
	if len(vms) == 0 {
		_, err := fmt.Fprintln(w, "No VMs found")
		return err
	}
	tw := newTable(w)
	fmt.Fprintln(tw, "ID\tNAME\tSTATE\tVCPUS\tMEMORY\tDISK\tNODE\tCREATED")
	for _, vm := range vms {
		fmt.Fprintf(tw, "%s\t%s\t%s\t%d\t%d MiB\t%d GiB\t%s\t%s\n",
			vm.ID, vm.Name, vm.State, vm.VCPUs, vm.MemoryMB, vm.DiskGB, orDash(derefString(vm.NodeID)), orDash(vm.CreatedAt))
	}
	return tw.Flush()
}

func printVM(w io.Writer, vm *api.VM) {
	field(w, "ID", vm.ID)
	field(w, "Name", vm.Name)
	field(w, "State", vm.State)
	field(w, "vCPUs", fmt.Sprintf("%d", vm.VCPUs))
	field(w, "Memory", fmt.Sprintf("%d MiB", vm.MemoryMB))
	field(w, "Disk", fmt.Sprintf("%d GiB", vm.DiskGB))
	field(w, "Node", orDash(derefString(vm.NodeID)))
	field(w, "Organization", orDash(derefString(vm.OrganizationID)))
	if vm.PlacedBy != "" {
		field(w, "Placed by", vm.PlacedBy)
	}
	if vm.RestoredFrom != "" {
		field(w, "Restored from", vm.RestoredFrom)
	}
	if vm.CreatedAt != "" {
		field(w, "Created", vm.CreatedAt)
	}
}
