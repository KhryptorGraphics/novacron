package main

import (
	"bytes"
	"context"
	"crypto/rand"
	"database/sql"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log"
	"net"
	"net/http"
	"net/netip"
	"os"
	"regexp"
	"runtime"
	"sort"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"time"

	"github.com/google/uuid"
	"github.com/gorilla/mux"
	"github.com/khryptorgraphics/novacron/backend/core/netutil"
	core_vm "github.com/khryptorgraphics/novacron/backend/core/vm"
)

// This file adds real cross-node pooling to the canonical api-server: a create
// submitted to any node is placed on whichever node has capacity (best-fit) and
// dispatched there, and /api/cluster reports the aggregate inventory. Placement is
// STATELESS -- each create fetches live capacity from every node, so there is no
// scheduler-state divergence across the independent api-servers.
//
// Honest scope: a VM runs on exactly one node (no single-system-image); the pool
// is the set of nodes' aggregate capacity, usable in parallel via placement.

// selfNodeID is this node's cluster id (NOVACRON_NODE_ID), defaulting to "local".
func selfNodeID() string {
	if id := strings.TrimSpace(os.Getenv("NOVACRON_NODE_ID")); id != "" {
		return id
	}
	return "local"
}

// vmCreateTimeout is the budget for a VM create (and the peer dispatch that
// serves it): NOVACRON_VM_CREATE_TIMEOUT as a Go duration, defaulting to 60s
// when unset, unparsable, or non-positive.
func vmCreateTimeout() time.Duration {
	raw := strings.TrimSpace(os.Getenv("NOVACRON_VM_CREATE_TIMEOUT"))
	if raw == "" {
		return 60 * time.Second
	}
	d, err := time.ParseDuration(raw)
	if err != nil || d <= 0 {
		return 60 * time.Second
	}
	return d
}

func internalSecretOK(r *http.Request) bool {
	// Fail-closed gate for every inbound node-to-node RPC: this node's own
	// NOVACRON_NODE_SECRETS credential when configured, plus the fabric-wide
	// NOVACRON_MIGRATION_SECRET while the fabric is mid-rollout. See
	// internalAuthOK in cluster_join.go for the credential model.
	return internalAuthOK(r)
}

// maxProbeBytes caps a single throughput probe payload (the heartbeat asks for
// NOVACRON_PROBE_BYTES, default 1 MiB; the cap bounds a hostile request).
const maxProbeBytes = 8 << 20

type probeReceipt struct {
	BytesReceived int64 `json:"bytes_received"`
	ElapsedNS     int64 `json:"elapsed_ns"`
}

// probePayload is a fixed pool of incompressible bytes served by
// /internal/cluster/probe. Random content keeps transparent compression in the
// path from inflating a measured rate; generated once (lazily) and shared.
var probePayload = func() []byte {
	b := make([]byte, maxProbeBytes)
	if _, err := rand.Read(b); err != nil {
		// crypto/rand failing is fatal-grade; a deterministic fill still gives
		// the probe a payload, and the measurement stays honest about bytes.
		for i := range b {
			b[i] = byte(i * 7)
		}
	}
	return b
}()

// NodeCapacity is one node's real capacity and live VM reservation. Reported per
// node -- the cluster aggregate is a SUM of these, not a shared pool a single VM
// can draw on.
type NodeCapacity struct {
	NodeID         string `json:"node_id"`
	Addr           string `json:"addr,omitempty"`
	Arch           string `json:"arch"`
	Cores          int    `json:"cores"`
	MemTotalMB     int64  `json:"mem_total_mb"`
	MemAllocatedMB int64  `json:"mem_allocated_mb"`
	StorageTotalGB int64  `json:"storage_total_gb"`
	StorageFreeGB  int64  `json:"storage_free_gb"`
	VMCount        int    `json:"vm_count"`
	Reachable      bool   `json:"reachable"`
	// DrainState is draining or drained while the node is in maintenance,
	// "" or active otherwise (see node_admin.go).
	DrainState string `json:"drain_state,omitempty"`
}

// memAvailMB is the memory a node can still reserve for VMs (total minus what its
// running VMs already reserve).
func (c NodeCapacity) memAvailMB() int64 { return c.MemTotalMB - c.MemAllocatedMB }

func localNodeCapacity(vmManager *core_vm.VMManager, storagePath string) NodeCapacity {
	var memAlloc int64
	var count int
	if vmManager != nil {
		_, memAlloc, count = vmManager.ClusterUsage()
	}
	nc := NodeCapacity{
		NodeID:         selfNodeID(),
		Arch:           runtime.GOARCH,
		Cores:          runtime.NumCPU(),
		MemTotalMB:     memTotalMB(),
		MemAllocatedMB: memAlloc,
		VMCount:        count,
		Reachable:      true,
	}
	nc.StorageTotalGB, nc.StorageFreeGB = storageGB(storagePath)
	return nc
}

func memTotalMB() int64 {
	data, err := os.ReadFile("/proc/meminfo")
	if err != nil {
		return 0
	}
	for _, line := range strings.Split(string(data), "\n") {
		if strings.HasPrefix(line, "MemTotal:") {
			f := strings.Fields(line) // "MemTotal:  N kB"
			if len(f) >= 2 {
				kb, _ := strconv.ParseInt(f[1], 10, 64)
				return kb / 1024
			}
		}
	}
	return 0
}

func storageGB(path string) (totalGB, freeGB int64) {
	var st syscall.Statfs_t
	if err := syscall.Statfs(path, &st); err != nil {
		return 0, 0
	}
	bs := int64(st.Bsize)
	totalGB = int64(st.Blocks) * bs / (1 << 30)
	freeGB = int64(st.Bavail) * bs / (1 << 30)
	return
}

// allNodeCapacities returns this node's capacity plus every peer's, for
// decisions (placement, migration targets, the transfer arch gate): a peer
// not yet observed is probed and waited for. Unreachable peers are included
// with Reachable=false so the inventory is honest. Peer capacities come from
// peerCapacities, which the heartbeat keeps fresh; only a missing or stale
// entry is probed here.
func allNodeCapacities(vmManager *core_vm.VMManager, storagePath string) []NodeCapacity {
	return nodeCapacities(vmManager, storagePath, true)
}

// inventoryNodeCapacities is allNodeCapacities for read-only views
// (/cluster, /cluster/nodes, marketplace browse): a peer not observed yet is
// reported unreachable instead of being waited for.
func inventoryNodeCapacities(vmManager *core_vm.VMManager, storagePath string) []NodeCapacity {
	return nodeCapacities(vmManager, storagePath, false)
}

func nodeCapacities(vmManager *core_vm.VMManager, storagePath string, wait bool) []NodeCapacity {
	caps := []NodeCapacity{localNodeCapacity(vmManager, storagePath)}
	if vmManager == nil {
		return caps
	}
	// Peers needing a probe are probed concurrently: a request costs the
	// slowest such peer (bounded by the probe's 5 s timeout), not the sum.
	peers := vmManager.MigrationPeers()
	ids := make([]string, 0, len(peers))
	for id := range peers {
		ids = append(ids, id)
	}
	sort.Strings(ids)
	out := make([]NodeCapacity, len(ids))
	var wg sync.WaitGroup
	for i, id := range ids {
		wg.Add(1)
		go func(i int, id string) {
			defer wg.Done()
			out[i] = peerCapacities.capacity(peers, id, wait)
		}(i, id)
	}
	wg.Wait()
	return append(caps, out...)
}

// errUnregisteredPeerAddr refuses an outbound credentialed request to an
// address no registered fabric peer owns.
var errUnregisteredPeerAddr = errors.New("address is not a registered fabric peer; peer credential withheld")

// fetchPeerCapacityFor fetches the capacity of the peer registered at addr,
// authenticating with the credential that belongs to that peer
// (NOVACRON_NODE_SECRETS entry when configured, else the cluster-wide secret):
// the peer accepts only its own credential where relevant. An address no
// entry of peers owns is refused without dialing, so a request-supplied
// address can never receive this node's credential.
func fetchPeerCapacityFor(peers map[string]string, addr string) (NodeCapacity, error) {
	nodeID, ok := registeredPeerAt(peers, addr)
	if !ok {
		return NodeCapacity{}, fmt.Errorf("%w: %s", errUnregisteredPeerAddr, addr)
	}
	secret, _ := nodeCredential(nodeID)
	return fetchPeerCapacityWithSecret(addr, secret)
}

// errInvalidPeerAddr refuses a peer address that is not a plain host:port.
var errInvalidPeerAddr = errors.New("peer address must be a plain host:port")

// peerHostnamePattern is a DNS hostname: dot-separated labels of letters,
// digits and inner hyphens.
var peerHostnamePattern = regexp.MustCompile(`^(?i)[a-z0-9]([a-z0-9-]{0,61}[a-z0-9])?(\.[a-z0-9]([a-z0-9-]{0,61}[a-z0-9])?)*$`)

// normalizePeerAddr returns addr rebuilt from its parsed host and port. A peer
// API address is a bare host:port: a scheme, path, query, userinfo or a port
// outside 1..65535 is refused, and so are unspecified, multicast and
// link-local IPs (169.254.0.0/16 and fe80::/10 hold cloud metadata services),
// so a join request cannot point this node's credentialed capacity call at
// anything but a host:port. Fabric peers on private ranges and loopback pass.
func normalizePeerAddr(addr string) (string, error) {
	host, portText, err := net.SplitHostPort(strings.TrimSpace(addr))
	if err != nil {
		return "", fmt.Errorf("%w: %v", errInvalidPeerAddr, err)
	}
	port, err := strconv.Atoi(portText)
	if err != nil || port < 1 || port > 65535 {
		return "", fmt.Errorf("%w: invalid port %q", errInvalidPeerAddr, portText)
	}
	portText = strconv.Itoa(port)
	if ip, err := netip.ParseAddr(host); err == nil {
		ip = ip.Unmap()
		if ip.Zone() != "" || ip.IsUnspecified() || ip.IsMulticast() ||
			ip.IsLinkLocalUnicast() || ip.IsLinkLocalMulticast() {
			return "", fmt.Errorf("%w: address %s is not a peer address", errInvalidPeerAddr, ip)
		}
		return net.JoinHostPort(ip.String(), portText), nil
	}
	// An all-numeric name is an IP spelling netip refused (e.g. leading zeros),
	// not a hostname.
	if len(host) > 253 || !peerHostnamePattern.MatchString(host) ||
		strings.Trim(host, "0123456789.") == "" {
		return "", fmt.Errorf("%w: invalid host %q", errInvalidPeerAddr, host)
	}
	return net.JoinHostPort(strings.ToLower(host), portText), nil
}

// fetchPeerCapacityWithSecret is fetchPeerCapacityFor with the credential
// supplied by the caller (the join/heartbeat paths must use the credential
// they resolved explicitly rather than re-reading env at call time). addr is
// normalized first: the request goes only to a plain host:port rebuilt from
// its parsed parts.
func fetchPeerCapacityWithSecret(addr, secret string) (NodeCapacity, error) {
	var c NodeCapacity
	peerAddr, err := normalizePeerAddr(addr)
	if err != nil {
		return c, err
	}
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	req, _ := http.NewRequestWithContext(ctx, http.MethodGet, netutil.PeerURL(peerAddr, "/internal/cluster/capacity"), nil)
	if secret != "" {
		req.Header.Set("X-Migration-Secret", secret)
	}
	resp, err := netutil.PeerHTTPClient().Do(req)
	if err != nil {
		return c, err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return c, fmt.Errorf("capacity RPC %s: %s", addr, resp.Status)
	}
	err = json.NewDecoder(resp.Body).Decode(&c)
	return c, err
}

// placeVM picks the reachable, in-service node that can fit the request and is
// least loaded by memory-utilization fraction (proportional balancing across
// heterogeneous nodes). Returns false if no node has room.
// ponytail: stateless fetch has a TOCTOU under CONCURRENT auto-creates -- two at
// once can pick the same node before either reservation lands. Sequential use is
// exact; add a reserve step only if concurrent cluster placement is needed.
func placeVM(caps []NodeCapacity, memMB int64, diskGB int) (NodeCapacity, bool) {
	var best NodeCapacity
	found := false
	bestFrac := 2.0
	for _, c := range caps {
		if !c.Reachable || c.MemTotalMB <= 0 || outOfService(c.DrainState) {
			continue
		}
		if c.memAvailMB() < memMB || c.StorageFreeGB < int64(diskGB) {
			continue
		}
		frac := float64(c.MemAllocatedMB+memMB) / float64(c.MemTotalMB)
		if !found || frac < bestFrac {
			best, bestFrac, found = c, frac, true
		}
	}
	return best, found
}

// clusterCreateSpec is the VM create payload passed to createVMLocal and over the
// /internal/vms/create dispatch RPC.
type clusterCreateSpec struct {
	Name       string                 `json:"name"`
	VCPUs      int                    `json:"vcpus,omitempty"`
	CPUShares  int                    `json:"cpu_shares,omitempty"`
	MemoryMB   int                    `json:"memory_mb,omitempty"`
	DiskSizeGB int                    `json:"disk_size_gb,omitempty"`
	Image      string                 `json:"image,omitempty"`
	Tags       map[string]interface{} `json:"tags,omitempty"`
	OwnerID    string                 `json:"owner_id,omitempty"`
	// OrganizationID is the creating identity's org (the JWT tenant claim
	// requireAuth exposes on the request context), carried over the
	// /internal/vms/create dispatch too so a peer stamps the SAME org the VM
	// and every usage event derived from it are attributed to. Whether this
	// node can stamp it is decided against its OWN organizations table (see
	// createVMLocal).
	OrganizationID string `json:"organization_id,omitempty"`
	// TenantID is accepted on the wire for backward compatibility; the
	// canonical vms table has no tenancy column, so it is not persisted.
	TenantID string `json:"tenant_id,omitempty"`
	// NetworkID names the catalog network (networks.id on THIS node) the
	// guest's primary NIC is bridged onto; empty = isolated user-mode NIC.
	// Persisted in vms.network_id, which blocks deleting the network while
	// the VM exists. Node-local: a VM on a catalog network is always placed
	// locally (see clusteredCreateHandler).
	NetworkID string `json:"network_id,omitempty"`
	// Fabric job (P2/G2): when Command is non-empty the Process driver runs
	// it instead of booting a KVM guest — the thinnest executor surface that
	// reuses VM create/dispatch/start/stop/logs end to end.
	Command string            `json:"command,omitempty"`
	Args    []string          `json:"args,omitempty"`
	Env     map[string]string `json:"env,omitempty"`
	// Host paths a sandboxed fabric job sees read-only / read-write (process
	// driver with NOVACRON_PROCESS_SANDBOX=bwrap); ignored otherwise.
	SandboxROPaths []string `json:"sandbox_ro_paths,omitempty"`
	SandboxRWPaths []string `json:"sandbox_rw_paths,omitempty"`
	// ProcessLimits caps a fabric job's memory, CPU and process count (process
	// driver; nil or zero fields take the executing node's
	// NOVACRON_PROCESS_*_LIMIT defaults). Ignored for KVM guests.
	ProcessLimits *core_vm.ProcessLimits `json:"process_limits,omitempty"`
	// PCIDevices are host PCI BDFs passed through to a KVM guest. Only
	// clusteredCreateHandler sets it (admins only); the creating node requires
	// each one in its own NOVACRON_PCI_ALLOWLIST (createVMLocal).
	PCIDevices []string `json:"pci_devices,omitempty"`
	// TrustedImagePath is the disk source chosen by server code: a backup
	// restore's file, or the path the creating node resolved spec.Image to
	// (resolveSpecImage). JSON can never set it, so no client or peer can
	// name a host path for a guest disk.
	TrustedImagePath string `json:"-"`
	// orgVia names, for a learned organization row, how the organization
	// reached this node (empty: "a create request").
	orgVia string
}

// createVMLocal provisions a VM on THIS node (manager create + DB row) and returns
// its id and state. Shared by the /vms route (local placement) and the
// /internal/vms/create dispatch RPC. node_id is stored as this node's id so the
// row records where the guest actually runs.

// sqlInsertVMRow inserts a VM row; with a network_id ($13) it inserts only
// while that network belongs to the VM's organization ($11) or is shared,
// share-locking the network row for the statement.
const sqlInsertVMRow = `
	INSERT INTO vms (id, name, state, cpu_cores, memory_mb, disk_gb, os_type, node_id, owner_id, requested_owner_id, organization_id, metadata, network_id, created_at, updated_at)
	SELECT $1, $2, $3, $4, $5, $6, $7, $8, NULLIF($9, '')::uuid, NULLIF($10, '')::uuid,
		(SELECT o.id FROM organizations o WHERE o.id = NULLIF($11, '')::uuid), $12, NULLIF($13, '')::uuid, NOW(), NOW()
	WHERE NULLIF($13, '') IS NULL OR EXISTS (
		SELECT 1 FROM networks n
		WHERE n.id = NULLIF($13, '')::uuid AND (n.shared OR n.organization_id = NULLIF($11, '')::uuid)
		FOR SHARE)
`

// runtimeTenant returns the in-memory quota-accounting bucket for a create.
// The canonical vms table has no tenancy column, so this label is used only
// for runtime accounting, never persisted.
func runtimeTenant(tenantID string) string {
	if strings.TrimSpace(tenantID) == "" {
		return "default"
	}
	return strings.TrimSpace(tenantID)
}

// vcpusOrDefault fills the canonical vms.cpu_cores NOT NULL column with the
// REAL guest vCPU count (the column used to hold the CPUShares scheduling
// weight). A legacy request without vcpus persists 1 core, which matches what
// the KVM driver boots when both VCPUs and CPUShares are unset (see
// driver_kvm_enhanced.go -smp derivation).
func vcpusOrDefault(vcpus int) int {
	if vcpus <= 0 {
		return 1
	}
	return vcpus
}

// orgLabelForVM normalizes an org claim for the uuid vms.organization_id
// column: whitespace is trimmed and a non-uuid tenant label (legacy tokens
// carry e.g. "default") is dropped instead of reaching a ::uuid cast, which
// would fail the whole create. Whether this node's organizations directory can
// actually resolve the id is decided by createVMLocal's INSERT.
func orgLabelForVM(raw string) string {
	org := strings.TrimSpace(raw)
	if u, err := uuid.Parse(org); err != nil {
		return ""
	} else {
		// Canonical (lowercase, dashed) form so a claim compares textually
		// equal to the value postgres stores/returns for the uuid column.
		return u.String()
	}
}

// createVMLocal provisions a VM on THIS node (manager create + DB row) and returns
// its id and state. Shared by the /vms route (local placement) and the
// /internal/vms/create dispatch RPC. node_id is stored as selfNodeID() (the
// cluster node id, not a nodes(id) UUID -- see novacron-ok7) so the row
// records where the guest actually runs and is queryable via plain SQL.
func createVMLocal(ctx context.Context, db *sql.DB, vmManager *core_vm.VMManager, spec clusterCreateSpec) (vmID, state string, err error) {
	vmID = uuid.NewString()
	state = "stopped" // canonical vm_state enum; reconciled to live state below
	ownerID := spec.OwnerID
	if _, err := uuid.Parse(ownerID); err != nil {
		ownerID = "" // non-uuid ownership is dropped; vms.owner_id is a users FK
	}
	// requestedOwnerID is set only when a validly-formatted owner UUID could
	// not be honoured locally (see the existence check below); owner_id
	// itself already answers "who owns this" when the owner does resolve, so
	// duplicating it into requested_owner_id there would be redundant.
	requestedOwnerID := ownerID
	// Cross-node creates land in the PEER's database, which has its own users
	// table: an owner that exists only on the submitting node would violate
	// vms_owner_id_fkey. Ownership is a local-directory concept, so when the
	// local DB has no such user the column is NULL and the requested owner is
	// preserved in vms.requested_owner_id instead (never silently invented).
	if ownerID != "" && db != nil {
		var ownerExists bool
		if err := db.QueryRow(`SELECT EXISTS (SELECT 1 FROM users WHERE id = $1)`, ownerID).Scan(&ownerExists); err != nil || !ownerExists {
			ownerID = ""
		}
	}
	if ownerID != "" {
		requestedOwnerID = "" // resolved locally: no divergence to record
	}
	// A catalog network must exist on THIS node before the guest is built
	// around its bridge (and before the FK insert below would refuse it).
	networkID := ""
	if strings.TrimSpace(spec.NetworkID) != "" {
		if db == nil {
			return "", "", fmt.Errorf("%w: no networks catalog", errUnknownNetwork)
		}
		if networkID, err = resolveCatalogNetworkForOrg(ctx, db, spec.NetworkID, spec.OrganizationID); err != nil {
			return "", "", err
		}
	}
	// The disk source is only ever a server-resolved path: an image name that
	// was not resolved on this node (resolveSpecImage) is refused here too.
	if spec.Image != "" && spec.TrustedImagePath == "" {
		return "", "", errInvalidImage
	}
	pciDevices, err := core_vm.AllowedPCIDevices(spec.PCIDevices)
	if err != nil {
		return "", "", err
	}
	imageLabel := spec.Image
	if imageLabel == "" {
		imageLabel = spec.TrustedImagePath
	}
	// A node in maintenance takes no new VMs, however the create reached it.
	if err := nodeInService(db, selfNodeID(), ""); err != nil {
		return "", "", err
	}
	if vmManager != nil {
		if _, cerr := vmManager.CreateVM(ctx, core_vm.CreateVMRequest{
			Name:                  spec.Name,
			AllowMissingOwnership: true,
			Spec: core_vm.VMConfig{
				ID: vmID, Name: spec.Name,
				// A fabric job (spec.Command set) runs as a Process VM; a
				// plain VM create boots a KVM guest as before.
				Type:  vmTypeForSpec(spec),
				VCPUs: spec.VCPUs, CPUShares: spec.CPUShares, MemoryMB: spec.MemoryMB, DiskSizeGB: spec.DiskSizeGB,
				Image: spec.TrustedImagePath, OwnerID: ownerID, OrganizationID: orgLabelForVM(spec.OrganizationID),
				Command: spec.Command, Args: spec.Args, Env: spec.Env,
				SandboxROPaths: spec.SandboxROPaths, SandboxRWPaths: spec.SandboxRWPaths,
				ProcessLimits:         spec.ProcessLimits,
				PCIPassthroughDevices: pciDevices,
				// Bridges the KVM guest's primary NIC onto the catalog
				// network (core/vm kvmNICArgs).
				NetworkID: networkID,
				// Runtime quota accounting needs a bucket even though the
				// canonical vms table has no tenancy column to persist.
				TenantID: runtimeTenant(spec.TenantID),
			},
		}); cerr != nil {
			return "", "", cerr
		}
		state = liveVMState(vmManager, vmID, state)
	}
	// cpu_cores is NOT NULL in the canonical schema and carries the REAL guest
	// vCPU count (novacron schema residue: it used to store the CPUShares
	// scheduling weight). vcpusOrDefault keeps the column NOT NULL for legacy
	// requests that do not set vcpus; cpu_shares stays in metadata.
	cores := vcpusOrDefault(spec.VCPUs)
	if spec.CPUShares <= 0 {
		spec.CPUShares = 1024 // manager-path NewVM default, for the metadata record
	}
	metadataPayload, _ := json.Marshal(map[string]interface{}{
		"cpu_shares": spec.CPUShares, "vcpus": cores, "memory_mb": spec.MemoryMB,
		"disk_size_gb": spec.DiskSizeGB, "image": imageLabel, "tags": spec.Tags,
	})
	// organization_id is an FK to the LOCAL organizations directory: a create
	// dispatched from a peer (or a backup restored from one, or a request with
	// a fabric-signed token) can name an org this node has never seen. Each
	// node keeps its own organizations table, so this node learns the org in
	// the INSERT's transaction (execWithLearnedOrg) and the VM and its usage
	// stay with the tenant. A legacy non-UUID tenant label (e.g. "default")
	// is stamped NULL by orgLabelForVM and the scalar subquery.
	orgID := orgLabelForVM(spec.OrganizationID)
	via := spec.orgVia
	if via == "" {
		via = "a create request"
	}
	// The network's tenancy is re-checked inside the INSERT and the network
	// row is share-locked for the statement, so a concurrent change that makes
	// the network private (PATCH /networks/{id}) either waits for this row or
	// makes the insert match nothing: the earlier check alone was a race.
	res, dberr := execWithLearnedOrg(ctx, db, orgID, via, sqlInsertVMRow,
		vmID, spec.Name, state, cores, spec.MemoryMB, spec.DiskSizeGB, nullableStringValue(imageLabel), selfNodeID(),
		ownerID, requestedOwnerID, orgID, metadataPayload, networkID)
	if dberr == nil && networkID != "" {
		if n, rerr := res.RowsAffected(); rerr == nil && n == 0 {
			dberr = fmt.Errorf("%w: no network %s on this node", errUnknownNetwork, networkID)
		}
	}
	if dberr != nil {
		if vmManager != nil {
			_ = vmManager.DeleteVM(context.Background(), vmID)
		}
		return "", "", dberr
	}
	return vmID, state, nil
}

// vmTypeForSpec picks the VM type for a create: a fabric job (Command set)
// runs as a Process VM; anything else boots a KVM guest as before.
func vmTypeForSpec(spec clusterCreateSpec) core_vm.VMType {
	if strings.TrimSpace(spec.Command) != "" {
		return core_vm.VMTypeProcess
	}
	return core_vm.VMTypeKVM
}

// dispatchCreateToPeerAs dispatches a create to nodeID at addr, authenticating
// with the credential that belongs to that node (nodeCredential): its
// NOVACRON_NODE_SECRETS entry when configured, else the cluster-wide secret.
// A peer whose credential we do not hold cannot be driven — its inbound gate
// accepts only its own credential (and the cluster secret while set).
func dispatchCreateToPeerAs(nodeID, addr string, spec clusterCreateSpec) (map[string]interface{}, error) {
	// The peer's allocation changes (or its create failed): the next
	// placement must see its live capacity, not the cached one.
	defer peerCapacities.forget(nodeID)
	body, _ := json.Marshal(spec)
	ctx, cancel := context.WithTimeout(context.Background(), vmCreateTimeout())
	defer cancel()
	req, _ := http.NewRequestWithContext(ctx, http.MethodPost, netutil.PeerURL(addr, "/internal/vms/create"), bytes.NewReader(body))
	req.Header.Set("Content-Type", "application/json")
	if secret, ok := nodeCredential(nodeID); ok {
		req.Header.Set("X-Migration-Secret", secret)
	}
	resp, err := netutil.PeerHTTPClient().Do(req)
	if err != nil {
		return nil, fmt.Errorf("dispatch create to %s: %w", addr, err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusCreated && resp.StatusCode != http.StatusOK {
		b, _ := io.ReadAll(io.LimitReader(resp.Body, 512))
		return nil, newPeerRejection(resp.StatusCode, b)
	}
	var out map[string]interface{}
	err = json.NewDecoder(resp.Body).Decode(&out)
	return out, err
}

// peerRejection is a peer's non-success answer to a dispatched create. A 4xx
// names a mistake in the request (an image the peer does not hold, a bad
// size), which the dispatching node relays; anything else stays internal.
type peerRejection struct {
	Status  int
	Message string // the peer's JSON "error", when it sent one
	Code    string // the peer's JSON "code", when it sent one
	Body    string
}

func (e *peerRejection) Error() string {
	return fmt.Sprintf("peer answered %d: %s", e.Status, e.Body)
}

// newPeerRejection reads a peer's non-success answer.
func newPeerRejection(status int, body []byte) *peerRejection {
	perr := &peerRejection{Status: status, Body: strings.TrimSpace(string(body))}
	var parsed struct {
		Error string `json:"error"`
		Code  string `json:"code"`
	}
	if json.Unmarshal(body, &parsed) == nil {
		perr.Message, perr.Code = parsed.Error, parsed.Code
	}
	return perr
}

// relayPeerRejection answers a failed dispatch: a peer 4xx with a message is
// relayed with its status, everything else is a 502 that names the node only.
func relayPeerRejection(w http.ResponseWriter, nodeID string, err error) {
	// A peer in maintenance keeps its 409 code.
	if writeOutOfService(w, err) {
		return
	}
	var perr *peerRejection
	if errors.As(err, &perr) && perr.Status >= 400 && perr.Status < 500 && perr.Status != http.StatusForbidden && perr.Message != "" {
		writeJSONError(w, perr.Status, perr.Message)
		return
	}
	log.Printf("cluster dispatch to node %s failed: %s", logSafe(nodeID), logSafe(err.Error()))
	writeJSONError(w, http.StatusBadGateway, fmt.Sprintf("cluster dispatch to node %s failed", nodeID))
}

// clusteredCreateHandler replaces the node-local /vms create with cluster
// placement: node_id ""/"auto"/"cluster" best-fits across all nodes; an explicit
// peer id dispatches there; this node's own id (or an unknown label) creates local.
func clusteredCreateHandler(db *sql.DB, vmManager *core_vm.VMManager, storagePath string) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		var req struct {
			Name       string                 `json:"name"`
			NodeID     string                 `json:"node_id"`
			Tags       map[string]interface{} `json:"tags,omitempty"`
			VCPUs      int                    `json:"vcpus,omitempty"`
			CPUShares  int                    `json:"cpu_shares,omitempty"`
			MemoryMB   int                    `json:"memory_mb,omitempty"`
			DiskSizeGB int                    `json:"disk_size_gb,omitempty"`
			Image      string                 `json:"image,omitempty"`
			// OrganizationID is advisory for admins ONLY (they may provision
			// into a named org); for everyone else the JWT claim owns the org
			// and a mismatching body value is a 403, not an override.
			OrganizationID string `json:"organization_id,omitempty"`
			// NetworkID attaches the guest to a catalog network of THIS
			// node (GET /networks), so it forces local placement.
			NetworkID string `json:"network_id,omitempty"`
			// PCIDevices passes host PCI devices (BDFs) through to the guest;
			// admins only.
			PCIDevices []string `json:"pci_devices,omitempty"`
		}
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			writeJSONError(w, http.StatusBadRequest, "invalid request body")
			return
		}
		if strings.TrimSpace(req.Name) == "" {
			writeJSONError(w, http.StatusBadRequest, "name is required")
			return
		}
		// Upper bound only: runtime.NumCPU clamping stays in the KVM driver.
		if req.VCPUs > 256 {
			writeJSONError(w, http.StatusBadRequest, "vcpus must be between 1 and 256")
			return
		}
		// Taking a host device away from its driver can take the host down.
		if len(req.PCIDevices) > 0 && !hasAnyRole(r.Context(), "admin", "super-admin") {
			writeJSONError(w, http.StatusForbidden, "pci_devices requires the admin role")
			return
		}
		// The image is a file NAME in the creating node's images directory;
		// reject any other shape here, before placement or dispatch.
		req.Image = strings.TrimSpace(req.Image)
		if req.Image != "" && !validImageName(req.Image) {
			writeJSONError(w, http.StatusBadRequest, errInvalidImage.Error())
			return
		}
		// requireAuth puts the (string) user_id claim on the context; only a
		// well-formed uuid can own a canonical vms row (owner_id -> users.id).
		userID, _ := r.Context().Value("user_id").(string)
		if _, err := uuid.Parse(userID); err != nil {
			userID = ""
		}
		// Org attribution: requireAuth exposes the JWT tenant claim as
		// organization_id, so the row -- and every usage event derived from it --
		// is attributed to the org that asked for the VM, on whichever node
		// placement picks (the org rides the dispatch payload). A label that is
		// not a uuid is dropped here exactly as createVMLocal drops it: legacy
		// tokens carry labels like "default", which the uuid column cannot hold.
		orgID, _ := r.Context().Value("organization_id").(string)
		orgID = orgLabelForVM(orgID)
		// Tenancy: the claim owns the org. A non-admin body organization_id
		// may only CONFIRM the claimed org (after normalization); anything
		// else is a cross-org provisioning attempt (403). Admins pass and may
		// provision into an explicitly named org.
		if bodyOrg := strings.TrimSpace(req.OrganizationID); bodyOrg != "" {
			role, _ := r.Context().Value("role").(string)
			if role == "admin" || role == "super-admin" {
				orgID = orgLabelForVM(bodyOrg)
			} else if orgLabelForVM(bodyOrg) != orgID {
				writeJSONError(w, http.StatusForbidden, "organization_id must match your organization")
				return
			}
		}
		// The network must belong to (or be shared with) the VM's organization.
		networkID := strings.TrimSpace(req.NetworkID)
		if networkID != "" {
			if db == nil {
				writeJSONError(w, http.StatusBadRequest, "network_id: no networks catalog")
				return
			}
			resolved, err := resolveCatalogNetworkForOrg(r.Context(), db, networkID, orgID)
			if errors.Is(err, errUnknownNetwork) {
				writeJSONError(w, http.StatusBadRequest, err.Error())
				return
			}
			if err != nil {
				writeJSONError(w, http.StatusInternalServerError, err.Error())
				return
			}
			networkID = resolved
		}
		spec := clusterCreateSpec{
			Name: req.Name, VCPUs: req.VCPUs, CPUShares: req.CPUShares, MemoryMB: req.MemoryMB,
			DiskSizeGB: req.DiskSizeGB, Image: req.Image, Tags: req.Tags,
			OwnerID: userID, OrganizationID: orgID, NetworkID: networkID,
			PCIDevices: req.PCIDevices,
		}

		target := strings.TrimSpace(req.NodeID)
		auto := target == "" || target == "auto" || target == "cluster"
		if networkID != "" {
			// The catalog is node-local: the bridge exists here, not on a
			// peer, so a networked VM is placed on this node.
			if !auto && target != selfNodeID() {
				writeJSONError(w, http.StatusBadRequest, fmt.Sprintf("network_id names a network of node %s; node_id %q cannot host it", selfNodeID(), target))
				return
			}
			auto, target = false, selfNodeID()
		}
		// A BDF names one host's hardware, which the scheduler cannot pick:
		// automatic placement builds the guest here. An explicit node_id still
		// dispatches there, and that node applies its own allowlist.
		if len(req.PCIDevices) > 0 && auto {
			auto, target = false, selfNodeID()
		}
		peers := map[string]string{}
		if vmManager != nil {
			peers = vmManager.MigrationPeers()
		}

		// Decide placement.
		extendWriteDeadline(w, vmCreateTimeout())
		var caps []NodeCapacity
		if auto {
			var err error
			if caps, err = withOwnDrainState(db, allNodeCapacities(vmManager, storagePath)); err != nil {
				writeInternalError(w, "failed to read node drain state", err)
				return
			}
		}
		var placedNode, placedBy string
		for {
			placedNode, placedBy = selfNodeID(), "explicit-local"
			var dispatchAddr string
			if auto {
				chosen, ok := placeVM(caps, int64(req.MemoryMB), req.DiskSizeGB)
				if !ok {
					writeJSONError(w, http.StatusServiceUnavailable, "no cluster node in service has capacity for this VM")
					return
				}
				placedNode, placedBy = chosen.NodeID, "cluster-scheduler(best-fit)"
				if chosen.NodeID != selfNodeID() {
					dispatchAddr = chosen.Addr
				}
			} else if addr, isPeer := peers[target]; isPeer && target != selfNodeID() {
				// A peer in maintenance refuses the dispatch below.
				placedNode, placedBy, dispatchAddr = target, "explicit-peer", addr
			}
			if dispatchAddr == "" {
				break
			}

			// Remote placement: dispatch to the chosen peer, pass its result through.
			out, err := dispatchCreateToPeerAs(placedNode, dispatchAddr, spec)
			var refusal *peerRejection
			if auto && errors.As(err, &refusal) && refusal.Code == nodeOutOfServiceCode {
				// It drained since its last heartbeat: place elsewhere.
				for i := range caps {
					if caps[i].NodeID == placedNode {
						caps[i].DrainState = nodeDrainDrained
					}
				}
				continue
			}
			if err != nil {
				relayPeerRejection(w, placedNode, err)
				return
			}
			out["placed_by"] = placedBy
			out["placed_on"] = placedNode
			writeJSON(w, http.StatusCreated, out)
			return
		}
		// Local placement: this node builds the disk, so it resolves the image.
		if err := resolveSpecImage(storagePath, &spec); err != nil {
			writeJSONError(w, http.StatusBadRequest, err.Error())
			return
		}
		ctx, cancel := context.WithTimeout(r.Context(), vmCreateTimeout())
		defer cancel()
		vmID, state, err := createVMLocal(ctx, db, vmManager, spec)
		if errors.Is(err, errUnknownNetwork) || errors.Is(err, errInvalidImage) || errors.Is(err, core_vm.ErrPCIPassthrough) {
			writeJSONError(w, http.StatusBadRequest, err.Error())
			return
		}
		if writeOutOfService(w, err) {
			return
		}
		if err != nil {
			writeInternalError(w, "failed to create VM", err)
			return
		}
		writeJSON(w, http.StatusCreated, map[string]interface{}{
			"id": vmID, "name": req.Name, "state": state, "status": state,
			"vcpus": vcpusOrDefault(spec.VCPUs), "memory_mb": req.MemoryMB, "disk_gb": req.DiskSizeGB,
			"node_id": selfNodeID(), "placed_on": placedNode, "placed_by": placedBy,
			"organization_id": nullableStringValue(orgID),
		})
	}
}

// fabricNodeView is one node on the authenticated inventory routes
// (/cluster, /cluster/nodes). Peer addresses and per-node VM counts expose the
// fabric's internal topology and other tenants' footprint, so only admins see
// them; every caller sees capacity, architecture and reachability.
type fabricNodeView struct {
	NodeID         string       `json:"node_id"`
	Addr           string       `json:"addr,omitempty"`
	Arch           string       `json:"arch"`
	Cores          int          `json:"cores"`
	MemTotalMB     int64        `json:"mem_total_mb"`
	MemAllocatedMB int64        `json:"mem_allocated_mb"`
	StorageTotalGB int64        `json:"storage_total_gb"`
	StorageFreeGB  int64        `json:"storage_free_gb"`
	VMCount        *int         `json:"vm_count,omitempty"`
	Reachable      bool         `json:"reachable"`
	DrainState     string       `json:"drain_state,omitempty"`
	Link           *linkProfile `json:"link,omitempty"`
}

func fabricNodeViews(nodes []nodeProfile, admin bool) []fabricNodeView {
	out := make([]fabricNodeView, len(nodes))
	for i, n := range nodes {
		v := fabricNodeView{
			NodeID: n.NodeID, Arch: n.Arch, Cores: n.Cores,
			MemTotalMB: n.MemTotalMB, MemAllocatedMB: n.MemAllocatedMB,
			StorageTotalGB: n.StorageTotalGB, StorageFreeGB: n.StorageFreeGB,
			Reachable: n.Reachable, DrainState: n.DrainState, Link: n.Link,
		}
		if admin {
			count := n.VMCount
			v.Addr, v.VMCount = n.Addr, &count
		}
		out[i] = v
	}
	return out
}

// registerClusterRoutes wires the cluster inventory + placement RPCs. /api/cluster
// is on the authed apiRouter; the /internal/* endpoints are node-to-node (shared
// secret), off the JWT router.
func registerClusterRoutes(root, apiRouter *mux.Router, db *sql.DB, vmManager *core_vm.VMManager, storagePath string) {
	// GET /api/images (+ the /internal/images peer RPC): the boot images a
	// create may name, per node.
	registerImageRoutes(root, apiRouter, vmManager, storagePath)

	// GET /api/cluster -- aggregate inventory across all nodes (per-node + sum).
	apiRouter.HandleFunc("/cluster", func(w http.ResponseWriter, r *http.Request) {
		nodes := loggedOwnDrainState(db, inventoryNodeCapacities(vmManager, storagePath))
		admin := hasAnyRole(r.Context(), "admin", "super-admin")
		agg := struct {
			Cores          int   `json:"cores"`
			MemTotalMB     int64 `json:"mem_total_mb"`
			MemAllocatedMB int64 `json:"mem_allocated_mb"`
			StorageTotalGB int64 `json:"storage_total_gb"`
			StorageFreeGB  int64 `json:"storage_free_gb"`
			VMCount        *int  `json:"vm_count,omitempty"` // admins only
			NodesReachable int   `json:"nodes_reachable"`
			NodesTotal     int   `json:"nodes_total"`
		}{NodesTotal: len(nodes)}
		vmCount := 0
		for _, n := range nodes {
			if !n.Reachable {
				continue
			}
			agg.NodesReachable++
			agg.Cores += n.Cores
			agg.MemTotalMB += n.MemTotalMB
			agg.MemAllocatedMB += n.MemAllocatedMB
			agg.StorageTotalGB += n.StorageTotalGB
			agg.StorageFreeGB += n.StorageFreeGB
			vmCount += n.VMCount
		}
		if admin {
			agg.VMCount = &vmCount
		}
		profiles := make([]nodeProfile, len(nodes))
		for i, n := range nodes {
			profiles[i] = nodeProfile{NodeCapacity: n}
		}
		writeJSON(w, http.StatusOK, map[string]interface{}{
			"nodes":     fabricNodeViews(profiles, admin),
			"aggregate": agg,
			"note":      "aggregate is the SUM of independent nodes' capacity, usable in parallel via placement -- not a single shared pool a VM can span",
		})
	}).Methods(http.MethodGet)

	// GET /internal/cluster/capacity -- this node's own capacity (node-to-node),
	// including its own maintenance state, so peers skip a node that drained
	// itself.
	root.HandleFunc("/internal/cluster/capacity", func(w http.ResponseWriter, r *http.Request) {
		if !internalSecretOK(r) {
			writeJSONError(w, http.StatusForbidden, "forbidden")
			return
		}
		capacity := loggedOwnDrainState(db, []NodeCapacity{localNodeCapacity(vmManager, storagePath)})
		writeJSON(w, http.StatusOK, capacity[0])
	}).Methods(http.MethodGet)

	// GET downloads the probe payload to measure peer -> local capacity. POST
	// measures local -> peer capacity and reports receiver-side elapsed time.
	root.HandleFunc("/internal/cluster/probe", clusterProbeHandler).Methods(http.MethodGet, http.MethodPost)

	// POST /internal/vms/create -- a coordinator dispatches a create here; we create
	// it locally and return {id, node_id, state}.
	root.HandleFunc("/internal/vms/create", func(w http.ResponseWriter, r *http.Request) {
		if !internalSecretOK(r) {
			writeJSONError(w, http.StatusForbidden, "forbidden")
			return
		}
		var spec clusterCreateSpec
		if err := json.NewDecoder(r.Body).Decode(&spec); err != nil {
			writeJSONError(w, http.StatusBadRequest, "invalid request body")
			return
		}
		if strings.TrimSpace(spec.Name) == "" {
			writeJSONError(w, http.StatusBadRequest, "name is required")
			return
		}
		// A peer names an image the same way a client does; this node builds
		// the disk, so it resolves the name in its own images directory.
		if err := resolveSpecImage(storagePath, &spec); err != nil {
			writeJSONError(w, http.StatusBadRequest, err.Error())
			return
		}
		extendWriteDeadline(w, vmCreateTimeout())
		ctx, cancel := context.WithTimeout(r.Context(), vmCreateTimeout())
		defer cancel()
		spec.orgVia = "a create dispatched by a fabric peer"
		vmID, state, err := createVMLocal(ctx, db, vmManager, spec)
		if errors.Is(err, errUnknownNetwork) || errors.Is(err, errInvalidImage) || errors.Is(err, core_vm.ErrPCIPassthrough) {
			writeJSONError(w, http.StatusBadRequest, err.Error())
			return
		}
		if writeOutOfService(w, err) {
			return
		}
		if err != nil {
			writeInternalError(w, "failed to create VM", err)
			return
		}
		// A dispatched fabric job is recorded HERE too, so the node actually
		// running the work shows it in its own job list (and a remote cancel
		// can mark it cancelled locally). Best-effort: the submitter keeps the
		// authoritative row, so a failure here only costs local visibility.
		if jobID, _ := spec.Tags["fabric_job_id"].(string); jobID != "" && db != nil {
			if _, jerr := db.ExecContext(ctx, sqlRecordDispatchedJob, jobID, vmID, selfNodeID(), spec.Command, jobStatusRunning, "dispatched", orgLabelForVM(spec.OrganizationID)); jerr != nil {
				log.Printf("fabric job row for dispatched %s not recorded: %v", logSafe(jobID), jerr)
			}
		}
		writeJSON(w, http.StatusCreated, map[string]interface{}{
			"id": vmID, "name": spec.Name, "state": state, "status": state, "node_id": selfNodeID(),
			// Echoed so a dispatched create reports the same attribution the
			// submitting node's local path does.
			"organization_id": nullableStringValue(orgLabelForVM(spec.OrganizationID)),
		})
	}).Methods(http.MethodPost)
}

// clusterProbeHandler serves both directions of the link throughput probe. The
// body limit is enforced here (maxProbeBytes) rather than by the global JSON cap,
// which exempts this path — a probe is binary payload, not a JSON document.
func clusterProbeHandler(w http.ResponseWriter, r *http.Request) {
	if !internalSecretOK(r) {
		writeJSONError(w, http.StatusForbidden, "forbidden")
		return
	}
	if r.Method == http.MethodGet {
		n, _ := strconv.Atoi(r.URL.Query().Get("bytes"))
		if n < 0 {
			n = 0
		}
		if n > maxProbeBytes {
			n = maxProbeBytes
		}
		w.Header().Set("Content-Type", "application/octet-stream")
		w.Header().Set("Content-Length", strconv.Itoa(n))
		w.WriteHeader(http.StatusOK)
		if n > 0 {
			_, _ = w.Write(probePayload[:n])
		}
		return
	}
	if r.ContentLength <= 0 || r.ContentLength > maxProbeBytes {
		writeJSONError(w, http.StatusBadRequest, "probe body must be between 1 byte and the configured limit")
		return
	}
	started := time.Now()
	received, err := io.CopyN(io.Discard, r.Body, r.ContentLength)
	if err != nil {
		writeJSONError(w, http.StatusBadRequest, "incomplete probe body")
		return
	}
	elapsed := time.Since(started)
	if elapsed <= 0 {
		elapsed = time.Nanosecond
	}
	writeJSON(w, http.StatusOK, probeReceipt{BytesReceived: received, ElapsedNS: elapsed.Nanoseconds()})
}

// sqlRecordDispatchedJob records a fabric job dispatched to this node; a
// repeated dispatch of the same job id is a no-op.
const sqlRecordDispatchedJob = `
	INSERT INTO fabric_jobs (id, vm_id, node_id, command, status, placed_by, organization_id, created_at, updated_at)
	VALUES ($1, $2, $3, $4, $5, $6, NULLIF($7, '')::uuid, NOW(), NOW())
	ON CONFLICT (id) DO NOTHING`
