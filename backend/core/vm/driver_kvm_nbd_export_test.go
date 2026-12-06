package vm

import (
	"context"
	"fmt"
	"io"
	"net"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
	"time"
)

// listenAddrsForPort returns the local addresses (hex, as in /proc/net/tcp*)
// of TCP sockets listening on port.
func listenAddrsForPort(t *testing.T, port int) []string {
	t.Helper()
	var out []string
	want := fmt.Sprintf(":%04X", port)
	for _, f := range []string{"/proc/net/tcp", "/proc/net/tcp6"} {
		raw, err := os.ReadFile(f)
		if err != nil {
			continue
		}
		for _, line := range strings.Split(string(raw), "\n")[1:] {
			fields := strings.Fields(line)
			if len(fields) > 3 && fields[3] == "0A" && strings.HasSuffix(fields[1], want) {
				out = append(out, fields[1])
			}
		}
	}
	return out
}

// TestBlockMigrationNBDExportBoundToAdvertisedHostSingleClient checks LD1: the
// writable, unauthenticated NBD export a block-migration destination opens
// listens only on the advertised address (not 0.0.0.0) and serves at most one
// client, so a second connection never gets an NBD handshake while the first
// (the source's mirror) holds the slot.
func TestBlockMigrationNBDExportBoundToAdvertisedHostSingleClient(t *testing.T) {
	qemuBin, _ := findQemuAndCirros()
	if qemuBin == "" {
		t.Skip("skip: no qemu-system for this arch")
	}
	if _, err := exec.LookPath("qemu-img"); err != nil {
		t.Skip("skip: qemu-img not installed")
	}
	base := t.TempDir()
	drv, err := newKVMDriverEnhanced(qemuBin, filepath.Join(base, "vms"), realQEMUStartupTimeout)
	if err != nil {
		t.Skipf("skip: KVM driver init failed: %v", err)
	}
	d := drv.(*KVMDriverEnhanced)
	ctx := context.Background()

	const destID = "ld1-dst"
	_, nbdURI, err := d.StartIncomingBlock(ctx, destID, filepath.Join(base, "dst"), "tcp:127.0.0.1:0", "127.0.0.1", 8<<20,
		VMConfig{ID: destID, Name: destID, Type: VMTypeKVM, MemoryMB: 128, CPUShares: 1})
	if err != nil {
		t.Fatalf("StartIncomingBlock: %v", err)
	}
	defer func() { _ = d.Stop(context.Background(), destID) }()

	hostport := strings.TrimPrefix(nbdURI, "nbd://")
	hostport = hostport[:strings.IndexByte(hostport, '/')]
	_, portStr, _ := net.SplitHostPort(hostport)
	port, _ := strconv.Atoi(portStr)

	addrs := listenAddrsForPort(t, port)
	if len(addrs) == 0 {
		t.Fatalf("no listener found for NBD port %d", port)
	}
	for _, a := range addrs {
		if a != fmt.Sprintf("0100007F:%04X", port) {
			t.Fatalf("NBD export listens on %s, want only 127.0.0.1:%d (never all interfaces)", a, port)
		}
	}

	readMagic := func(c net.Conn) error {
		_ = c.SetReadDeadline(time.Now().Add(1500 * time.Millisecond))
		buf := make([]byte, 8)
		if _, err := io.ReadFull(c, buf); err != nil {
			return err
		}
		if string(buf) != "NBDMAGIC" {
			return fmt.Errorf("unexpected greeting %q", buf)
		}
		return nil
	}
	first, err := net.Dial("tcp", hostport)
	if err != nil {
		t.Fatalf("first NBD client: %v", err)
	}
	defer first.Close()
	if err := readMagic(first); err != nil {
		t.Fatalf("first NBD client got no handshake: %v", err)
	}
	second, err := net.Dial("tcp", hostport)
	if err == nil {
		defer second.Close()
		if err := readMagic(second); err == nil {
			t.Fatal("second NBD client was served while the first held the export (max-connections not enforced)")
		}
	}
}
