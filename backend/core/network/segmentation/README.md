# network/segmentation (library, not wired into the server)

No NovaCron binary imports this package or its subpackages. Guest
networking in the product is the api-server's network catalog: per-node
Linux bridges created through `network/provision`
(`backend/cmd/api-server/networks.go`).

Everything here models policy in memory; nothing programs the host kernel
(no iptables, nftables, netlink or Open vSwitch calls), and there are no
tests.

| Path | What it does | Real vs simulated |
|---|---|---|
| `segmentation_manager.go` | Ties tenants, firewall, QoS and SDN together. | Applying a change only logs it. |
| `tenant/` | Tenant networks, VXLAN/VLAN id allocation, address pools. | In-memory allocation. |
| `firewall/` | Micro-segmentation rules, connection tracking, threat lists. | Rules are evaluated in memory; some match checks always return true and the blacklist holds sample documentation addresses. |
| `qos/` | Traffic classes, token buckets, schedulers. | Rule matching always picks the first rule; packet transmission is simulated. |
| `sdn/` | OpenFlow-style controller and a policy compiler to flow entries. | Listens on TCP, but the switch handshake and statistics are simulated; label, namespace and service lookups return example data; port ranges use only the first port. |
