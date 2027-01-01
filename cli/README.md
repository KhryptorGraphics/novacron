# NovaCron CLI

`novacron` talks to a NovaCron api-server (`backend/cmd/api-server`): virtual
machines and their backups, fabric jobs, transfers, usage and invoices, and the
capacity marketplace.

## Build

```bash
cd cli
go build -o novacron ./cmd/novacron
./novacron version
```

Release archives for Linux, macOS and Windows are built by
`.github/workflows/release.yml`.

## First use

```bash
# Add a cluster (a name for one api-server URL), log in, and make it current.
novacron login --cluster lab --server http://10.0.0.5:8090 --user admin@example.com

# Or in two steps:
novacron config set-cluster lab --server http://10.0.0.5:8090
novacron login --cluster lab --user admin@example.com
```

The password is read from the terminal without echo, from standard input with
`--password-stdin`, or from `$NOVACRON_PASSWORD`. Accounts with two-factor
authentication are asked for a code (or pass `--otp`, with `--backup-code` for a
backup code).

Configuration lives in `~/.novacron/config.yaml`; sessions in `tokens.json`
next to it (mode 0600). `--config FILE` selects another pair. An expired access
token is renewed with the stored refresh token before a command runs; the
server rotates refresh tokens, so the renewed session replaces the old one.

## Commands

| Command | What it does |
|---|---|
| `login`, `logout`, `whoami` | Open, revoke and show the session of the current cluster |
| `config set-cluster`, `use-cluster`, `get-clusters`, `delete-cluster`, `view` | Manage the cluster list |
| `images [--node NODE]` | Boot images in a node's image directory |
| `vm list`, `get`, `create`, `delete` | VMs of your organization; `create` lets the scheduler place the guest unless `--node` is given, and `--image` takes a file name from `novacron images`; `create --pci-device BDF` (repeatable, admins only) passes a host PCI device through |
| `vm start`, `stop`, `pause`, `resume`, `restart` | Power actions |
| `vm migrate VM --to NODE` | Move a VM to another fabric node (live for a running guest) |
| `vm metrics VM` | Latest recorded CPU and memory usage |
| `backup create VM`, `list [--vm VM]`, `get`, `restore --name`, `delete` | Full-disk backups of KVM guests; the guest is paused during the copy; `list` shows the newest 10000 and warns when there are more; `restore --node` restores on another fabric node |
| `fabric nodes`, `jobs`, `job submit/status/cancel`, `transfers`, `transfer`, `usage`, `invoices` | The compute fabric and its billing |
| `marketplace offers`, `order`, `orders`, `cancel`, `earnings` | Rent capacity from fabric operators, or read your earnings as one |
| `completion bash/zsh/fish/powershell` | Shell completion script |

Global flags: `-c/--cluster NAME` uses another cluster for one command,
`-o json|yaml` prints the server's data instead of a table (`$NOVACRON_OUTPUT`
sets the default), `--insecure` skips TLS verification.

Creating, powering, migrating and deleting VMs needs the operator role or
above; the server's refusal is printed as is.

Errors print one line (`Error: ...`, carrying the server's reason) and exit
with status 1.

## Tests

```bash
cd cli && go test -race ./...
```
