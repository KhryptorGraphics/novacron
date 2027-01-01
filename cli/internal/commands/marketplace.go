package commands

import (
	"context"
	"fmt"
	"io"
	"strings"

	"github.com/novacron/cli/pkg/api"
	"github.com/novacron/cli/pkg/service"
	"github.com/spf13/cobra"
)

// newMarketplaceService builds the marketplace service for the current
// cluster. It is a package variable so tests can point the commands at a test
// server.
var newMarketplaceService = marketplaceServiceFromConfig

// marketplaceServiceFromConfig builds the marketplace service on the current
// cluster's API client.
func marketplaceServiceFromConfig() (*service.MarketplaceService, error) {
	client, err := clusterAPIClient()
	if err != nil {
		return nil, err
	}

	return service.NewMarketplaceService(client), nil
}

// NewMarketplaceCommand creates the marketplace command group
func NewMarketplaceCommand() *cobra.Command {
	cmd := &cobra.Command{
		Use:   "marketplace",
		Short: "Rent capacity from fabric operators",
		Long: `Commands for the compute marketplace.

Operators sell capacity on their fabric nodes as offers. An order creates a KVM
guest on the offer's node; its measured usage is invoiced at the offer's prices
and paid out to the operator less the platform fee.`,
	}

	cmd.AddCommand(
		newMarketplaceOffersCommand(),
		newMarketplaceOrderCommand(),
		newMarketplaceOrdersCommand(),
		newMarketplaceCancelCommand(),
		newMarketplaceEarningsCommand(),
	)

	return cmd
}

// newMarketplaceOffersCommand creates the marketplace offers list command
func newMarketplaceOffersCommand() *cobra.Command {
	var filter api.MarketplaceOfferFilter
	cmd := &cobra.Command{
		Use:   "offers",
		Short: "List active offers",
		Long:  "List the active offers of active operators with their prices, node capacity and rating",
		Args:  cobra.NoArgs,
		RunE: func(cmd *cobra.Command, args []string) error {
			svc, err := newMarketplaceService()
			if err != nil {
				return err
			}

			ctx, cancel := context.WithTimeout(context.Background(), fabricReadTimeout)
			defer cancel()

			offers, err := svc.ListOffers(ctx, filter)
			if err != nil {
				return err
			}

			return printPayload(cmd, offers, func(w io.Writer) error {
				return printMarketplaceOffers(w, offers)
			})
		},
	}
	cmd.Flags().StringVar(&filter.Arch, "arch", "", "only offers on nodes of this architecture (e.g. x86_64, arm64)")
	cmd.Flags().StringVar(&filter.Sort, "sort", "", "order by price (default), rating or capacity")
	return cmd
}

// newMarketplaceOrderCommand creates the marketplace order command. The order
// waits for the guest to be created and started, so it gets the job budget.
func newMarketplaceOrderCommand() *cobra.Command {
	var req api.MarketplaceOrderRequest
	cmd := &cobra.Command{
		Use:   "order",
		Short: "Buy a VM on an offer",
		Long: `Buy a KVM guest on an offer.

The guest is created and started on the offer's node before the command
returns. It is billed at the offer's prices at the time of the order.`,
		Args: cobra.NoArgs,
		RunE: func(cmd *cobra.Command, args []string) error {
			if err := validateMarketplaceOrder(req); err != nil {
				return err
			}

			svc, err := newMarketplaceService()
			if err != nil {
				return err
			}

			ctx, cancel := context.WithTimeout(context.Background(), fabricJobTimeout)
			defer cancel()

			order, err := svc.CreateOrder(ctx, req)
			if err != nil {
				return err
			}

			return printPayload(cmd, order, func(w io.Writer) error {
				return printMarketplaceOrder(w, order)
			})
		},
	}
	cmd.Flags().StringVar(&req.OfferID, "offer", "", "offer id (required)")
	cmd.Flags().StringVar(&req.Name, "name", "", "name of the VM (required)")
	cmd.Flags().IntVar(&req.VCPUs, "vcpus", 0, "virtual CPUs (required)")
	cmd.Flags().IntVar(&req.MemoryMB, "memory-mb", 0, "memory in MB (required)")
	cmd.Flags().IntVar(&req.DiskSizeGB, "disk-gb", 0, "disk size in GB (required)")
	cmd.Flags().StringVar(&req.Image, "image", "", "file name of an image on the offer's node, as listed by 'novacron images --node NODE' (default: none, the guest boots a blank disk)")
	for _, name := range []string{"offer", "name", "vcpus", "memory-mb", "disk-gb"} {
		_ = cmd.MarkFlagRequired(name)
	}
	return cmd
}

// validateMarketplaceOrder rejects blank identifiers and non-positive sizes
// before anything is sent.
func validateMarketplaceOrder(req api.MarketplaceOrderRequest) error {
	if strings.TrimSpace(req.OfferID) == "" {
		return fmt.Errorf("--offer is required")
	}
	if strings.TrimSpace(req.Name) == "" {
		return fmt.Errorf("--name is required")
	}
	if req.VCPUs <= 0 {
		return fmt.Errorf("--vcpus must be positive")
	}
	if req.MemoryMB <= 0 {
		return fmt.Errorf("--memory-mb must be positive")
	}
	if req.DiskSizeGB <= 0 {
		return fmt.Errorf("--disk-gb must be positive")
	}
	return nil
}

// newMarketplaceOrdersCommand creates the marketplace orders list command
func newMarketplaceOrdersCommand() *cobra.Command {
	var role string
	cmd := &cobra.Command{
		Use:   "orders",
		Short: "List orders with their live VM state",
		Long: `List your organization's purchases, or with --role operator the orders placed
on your offers. Admins see every order. Each order shows its guest's live state;
"unreachable" means the node holding it could not be asked.`,
		Args: cobra.NoArgs,
		RunE: func(cmd *cobra.Command, args []string) error {
			svc, err := newMarketplaceService()
			if err != nil {
				return err
			}

			ctx, cancel := context.WithTimeout(context.Background(), fabricReadTimeout)
			defer cancel()

			orders, err := svc.ListOrders(ctx, role)
			if err != nil {
				return err
			}

			return printPayload(cmd, orders, func(w io.Writer) error {
				return printMarketplaceOrders(w, orders)
			})
		},
	}
	cmd.Flags().StringVar(&role, "role", "", "buyer (default) or operator")
	return cmd
}

// newMarketplaceCancelCommand creates the marketplace cancel command. It
// deletes the guest, so it gets the job budget.
func newMarketplaceCancelCommand() *cobra.Command {
	return &cobra.Command{
		Use:   "cancel <order-id>",
		Short: "Cancel an active order",
		Long:  "Cancel an active order: its VM is deleted and billing for it stops",
		Args:  cobra.ExactArgs(1),
		RunE: func(cmd *cobra.Command, args []string) error {
			svc, err := newMarketplaceService()
			if err != nil {
				return err
			}

			ctx, cancel := context.WithTimeout(context.Background(), fabricJobTimeout)
			defer cancel()

			order, err := svc.CancelOrder(ctx, args[0])
			if err != nil {
				return err
			}

			return printPayload(cmd, order, func(w io.Writer) error {
				_, err := fmt.Fprintf(w, "Order %s cancelled (status %s)\n", args[0], orDash(order.Status))
				return err
			})
		},
	}
}

// newMarketplaceEarningsCommand creates the marketplace earnings command
func newMarketplaceEarningsCommand() *cobra.Command {
	return &cobra.Command{
		Use:   "earnings",
		Short: "Show your operator earnings",
		Long: `Show what your offers have earned, after the platform fee.

Pending is on invoices not yet paid, accrued is on paid invoices awaiting a
payout, paid has been paid out.`,
		Args: cobra.NoArgs,
		RunE: func(cmd *cobra.Command, args []string) error {
			svc, err := newMarketplaceService()
			if err != nil {
				return err
			}

			ctx, cancel := context.WithTimeout(context.Background(), fabricReadTimeout)
			defer cancel()

			earnings, err := svc.Earnings(ctx)
			if err != nil {
				return err
			}

			return printPayload(cmd, earnings, func(w io.Writer) error {
				return printMarketplaceEarnings(w, earnings)
			})
		},
	}
}

// printMarketplaceOffers writes the offer list, one row per offer.
func printMarketplaceOffers(w io.Writer, offers []api.MarketplaceOffer) error {
	if len(offers) == 0 {
		_, err := fmt.Fprintln(w, "No offers found")
		return err
	}

	tw := newTable(w)
	fmt.Fprintln(tw, "OFFER ID\tTITLE\tOPERATOR\tNODE\tARCH\tVCPU PRICE\tMAX SIZE\tMEM FREE\tREACHABLE\tRATING")
	for _, offer := range offers {
		arch, memFree, reachable := "-", "-", "-"
		if offer.Node != nil {
			arch = orDash(offer.Node.Arch)
			memFree = formatBytes(offer.Node.MemAvailableMB * 1024 * 1024)
			reachable = yesNo(offer.Node.Reachable)
		}
		fmt.Fprintf(tw, "%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n",
			offer.ID,
			orDash(offer.Title),
			orDash(offer.OperatorName),
			orDash(offer.NodeID),
			arch,
			formatVCPUPrice(offer.USDPerVCPUHour),
			formatOrderSize(offer.MaxVCPUs, offer.MaxMemoryMB, offer.MaxDiskGB),
			memFree,
			reachable,
			formatRating(offer.RatingAvg, offer.RatingCount),
		)
	}

	return tw.Flush()
}

// printMarketplaceOrder writes one order's fields.
func printMarketplaceOrder(w io.Writer, order *api.MarketplaceOrder) error {
	field(w, "Order ID", order.ID)
	field(w, "Status", orDash(order.Status))
	field(w, "Offer", orDash(order.OfferTitle))
	field(w, "Node", orDash(order.NodeID))
	field(w, "VM", orDash(order.VMID))
	field(w, "Size", formatOrderSize(order.VCPUs, order.MemoryMB, order.DiskGB))
	field(w, "Price", formatVCPUPrice(order.USDPerVCPUHour))
	if order.Error != "" {
		field(w, "Error", order.Error)
	}
	return nil
}

// printMarketplaceOrders writes the order list, one row per order.
func printMarketplaceOrders(w io.Writer, orders []api.MarketplaceOrder) error {
	if len(orders) == 0 {
		_, err := fmt.Fprintln(w, "No orders found")
		return err
	}

	tw := newTable(w)
	fmt.Fprintln(tw, "ORDER ID\tNAME\tOFFER\tNODE\tSIZE\tSTATUS\tVM STATE\tSTARTED")
	for _, order := range orders {
		fmt.Fprintf(tw, "%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n",
			order.ID,
			orDash(order.Name),
			orDash(order.OfferTitle),
			orDash(order.NodeID),
			formatOrderSize(order.VCPUs, order.MemoryMB, order.DiskGB),
			orDash(order.Status),
			orDash(order.VMState),
			orDash(derefString(order.StartedAt)),
		)
	}

	return tw.Flush()
}

// printMarketplaceEarnings writes the totals, then the per-offer and monthly
// tables.
func printMarketplaceEarnings(w io.Writer, e *api.MarketplaceEarnings) error {
	field(w, "Pending", formatCents(e.PendingCents))
	field(w, "Accrued", formatCents(e.AccruedCents))
	field(w, "Paid", formatCents(e.PaidCents))

	fmt.Fprintln(w)
	if len(e.ByOffer) == 0 {
		fmt.Fprintln(w, "No offer earnings yet")
	} else {
		tw := newTable(w)
		fmt.Fprintln(tw, "OFFER ID\tTITLE\tORDERS\tGROSS\tNET")
		for _, offer := range e.ByOffer {
			fmt.Fprintf(tw, "%s\t%s\t%d\t%s\t%s\n",
				offer.OfferID, orDash(offer.Title), offer.Orders,
				formatCents(offer.GrossCents), formatCents(offer.NetCents))
		}
		if err := tw.Flush(); err != nil {
			return err
		}
	}

	if len(e.Monthly) == 0 {
		return nil
	}
	fmt.Fprintln(w)
	tw := newTable(w)
	fmt.Fprintln(tw, "MONTH\tGROSS\tNET")
	for _, month := range e.Monthly {
		fmt.Fprintf(tw, "%s\t%s\t%s\n", month.Month, formatCents(month.GrossCents), formatCents(month.NetCents))
	}
	return tw.Flush()
}

// formatVCPUPrice renders the headline price of an offer or order.
func formatVCPUPrice(usd float64) string {
	return fmt.Sprintf("$%.4f/vCPU-h", usd)
}

// formatOrderSize renders a guest size (or an offer's maximum one).
func formatOrderSize(vcpus, memoryMB, diskGB int) string {
	return fmt.Sprintf("%d vCPU, %d MB, %d GB", vcpus, memoryMB, diskGB)
}

// formatRating renders the average rating with its review count; an offer
// nobody has reviewed has no rating.
func formatRating(avg float64, count int) string {
	if count == 0 {
		return "-"
	}
	return fmt.Sprintf("%.1f (%d)", avg, count)
}

func derefString(value *string) string {
	if value == nil {
		return ""
	}
	return *value
}
