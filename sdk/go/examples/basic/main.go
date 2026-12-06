// Command basic logs in to a NovaCron api-server, lists the fabric's nodes and
// the caller's VMs, creates a small VM, reads it back and deletes it.
//
//	NOVACRON_URL=http://127.0.0.1:8090 NOVACRON_USER=admin@example.com \
//	NOVACRON_PASSWORD=... go run ./examples/basic -image cirros.qcow2
//
// The account needs the operator role or above to create and delete VMs.
package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"log"
	"os"
	"time"

	"github.com/novacron/dwcp-sdk-go/novacron"
)

func main() {
	name := flag.String("name", fmt.Sprintf("sdk-example-%d", time.Now().Unix()), "name of the VM to create")
	image := flag.String("image", "", "file name of an image on the node, from ListImages (empty: a blank disk)")
	keep := flag.Bool("keep", false, "keep the VM instead of deleting it")
	flag.Parse()

	if err := run(*name, *image, *keep); err != nil {
		log.Fatal(err)
	}
}

func run(name, image string, keep bool) error {
	server, user, password := os.Getenv("NOVACRON_URL"), os.Getenv("NOVACRON_USER"), os.Getenv("NOVACRON_PASSWORD")
	if server == "" || user == "" || password == "" {
		return errors.New("set NOVACRON_URL, NOVACRON_USER and NOVACRON_PASSWORD")
	}

	client, err := novacron.NewClient(server)
	if err != nil {
		return err
	}
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Minute)
	defer cancel()

	session, err := client.Login(ctx, user, password)
	var twoFactor *novacron.TwoFactorRequiredError
	if errors.As(err, &twoFactor) {
		return errors.New("this account requires a two-factor code; use VerifyTwoFactor")
	}
	if err != nil {
		return fmt.Errorf("login: %w", err)
	}
	fmt.Printf("logged in as %s (role %s), token expires %s\n", session.User.Email, session.User.Role, session.ExpiresAt)

	nodes, err := client.ListNodes(ctx)
	if err != nil {
		return fmt.Errorf("list nodes: %w", err)
	}
	for _, n := range nodes {
		fmt.Printf("node %s: %s, %d cores, %d/%d MiB allocated, %d GiB free, reachable=%t\n",
			n.NodeID, n.Arch, n.Cores, n.MemAllocatedMB, n.MemTotalMB, n.StorageFreeGB, n.Reachable)
	}

	images, err := client.ListImages(ctx, "")
	if err != nil {
		return fmt.Errorf("list images: %w", err)
	}
	for _, img := range images {
		fmt.Printf("image %s (%s, %d bytes)\n", img.Name, img.Format, img.SizeBytes)
	}

	vms, err := client.ListVMs(ctx)
	if err != nil {
		return fmt.Errorf("list VMs: %w", err)
	}
	fmt.Printf("%d VMs visible\n", len(vms))

	vm, err := client.CreateVM(ctx, novacron.CreateVMRequest{Name: name, VCPUs: 1, MemoryMB: 256, DiskSizeGB: 1, Image: image})
	if err != nil {
		return fmt.Errorf("create VM: %w", err)
	}
	fmt.Printf("created VM %s (%s) on %s, state %s, placed by %s\n", vm.ID, vm.Name, vm.PlacedOn, vm.State, vm.PlacedBy)

	got, err := client.GetVM(ctx, vm.ID)
	if err != nil {
		return fmt.Errorf("get VM: %w", err)
	}
	fmt.Printf("read back VM %s: state %s, %d vCPU, %d MiB\n", got.ID, got.State, got.VCPUs, got.MemoryMB)

	if keep {
		return nil
	}
	if err := client.DeleteVM(ctx, vm.ID); err != nil {
		return fmt.Errorf("delete VM: %w", err)
	}
	if _, err := client.GetVM(ctx, vm.ID); !novacron.IsNotFound(err) {
		return fmt.Errorf("VM %s still readable after delete (err %v)", vm.ID, err)
	}
	fmt.Printf("deleted VM %s\n", vm.ID)
	return nil
}
