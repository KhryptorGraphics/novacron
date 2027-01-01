# NovaCron SDK Reference Guide

The SDKs are clients of the api-server's REST API (`backend/cmd/api-server`,
port 8090 by default). `docs/CANONICAL_CONTRACT_MATRIX.md` lists every route
with its role and status codes. There is no binary DWCP protocol client and no
Rust SDK.

## Coverage

| | Go (`sdk/go`) | Python (`sdk/python`) | TypeScript (`sdk/typescript`) |
|---|---|---|---|
| Login with 2FA, token refresh, logout | yes | yes | login without 2FA |
| VMs: list, create, power, migrate, metrics, delete | yes | yes | no |
| Boot images, VM backups and restore | yes | yes | no |
| Migration transfers | yes | yes | yes |
| Fabric nodes and jobs | yes | no | yes |
| Usage summary and invoices | yes | no | yes |
| Marketplace offers, orders and earnings | yes | no | yes |
| Marketplace operator registration, single order | yes | no | no |

List calls return every item, reading all pages. Backup lists have no pages:
they hold at most 10000 backups and say when more exist.

## Install

Install from a checkout of this repository:

```bash
# Go 1.26+
go mod edit -require=github.com/novacron/dwcp-sdk-go@v0.0.0 \
  -replace=github.com/novacron/dwcp-sdk-go=/path/to/novacron/sdk/go
# Python 3.10+
pip install /path/to/novacron/sdk/python
# Node.js 18+
(cd /path/to/novacron/sdk/typescript && npm ci --ignore-scripts && npm run build)
npm install /path/to/novacron/sdk/typescript
```

Use an `https://` URL when the server runs with `TLS_ENABLED=true`. For a
private CA, give the Go client an `http.Client` with `WithHTTPClient`, the
Python client a `transport`, and Node.js `NODE_EXTRA_CA_CERTS`.

## Roles

Reads cover the caller's own organization (admins see all). Creating, powering,
migrating and deleting VMs, backing them up, transfers and marketplace operator
and order actions need the operator role or above. Submitting a fabric job needs
an admin: the job runs a native command on a node, sandboxed only where that
node enables bubblewrap.

## Go

```go
package main

import (
	"context"
	"errors"
	"fmt"
	"log"
	"os"
	"time"

	"github.com/novacron/dwcp-sdk-go/novacron"
)

func main() {
	client, err := novacron.NewClient("http://127.0.0.1:8090")
	if err != nil {
		log.Fatal(err)
	}
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Minute)
	defer cancel()

	_, err = client.Login(ctx, "operator@example.com", os.Getenv("NOVACRON_PASSWORD"))
	var twoFactor *novacron.TwoFactorRequiredError
	if errors.As(err, &twoFactor) {
		_, err = client.VerifyTwoFactor(ctx, twoFactor.TempToken, os.Getenv("NOVACRON_OTP"), false)
	}
	if err != nil {
		log.Fatal(err)
	}

	vm, err := client.CreateVM(ctx, novacron.CreateVMRequest{Name: "web-1", VCPUs: 1, MemoryMB: 512, DiskSizeGB: 2})
	if err != nil {
		log.Fatal(err)
	}
	if _, err := client.PowerVM(ctx, vm.ID, novacron.Start); err != nil {
		log.Fatal(err)
	}
	moved, err := client.MigrateVM(ctx, vm.ID, "node-b")
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(moved.NodeID, moved.Warnings)
}
```

| Area | Methods |
|---|---|
| Session | `Login`, `VerifyTwoFactor`, `Refresh`, `Logout`, `Me`; `WithToken` for an existing token |
| VMs | `ListVMs`, `GetVM`, `CreateVM`, `PowerVM` (`Start`, `Stop`, `Pause`, `Resume`, `Restart`), `MigrateVM`, `GetVMMetrics` (nil before the first sample), `DeleteVM` |
| Images, backups | `ListImages`, `CreateBackup`, `ListBackups` (`backups, truncated, err`), `GetBackup`, `RestoreBackup`, `DeleteBackup` |
| Fabric | `ListNodes`, `SubmitJob`, `ListJobs`, `GetJob`, `CancelJob`, `SubmitTransfer`, `ListTransfers`, `GetTransfer` |
| Billing | `GetUsageSummary`, `ListInvoices`, `GetInvoice` |
| Marketplace | `RegisterOperator`, `GetMyOperator`, `ListOffers`, `GetOffer`, `CreateOrder`, `ListOrders`, `GetOrder`, `CancelOrder`, `GetEarnings` |

Each request is bounded by its context's deadline, or by 30 s without one, so
give creating, migrating, restoring and ordering a deadline of minutes. A non-2xx
answer is an `*APIError` (`StatusCode`, `Message`); `IsNotFound(err)` matches
404, which the server also answers for other organizations' resources.

## Python

```python
import asyncio
import os

from novacron import CreateVMRequest, NovaCronClient, TwoFactorRequiredError


async def main():
    async with NovaCronClient("http://127.0.0.1:8090") as client:
        try:
            await client.login("operator@example.com", os.environ["NOVACRON_PASSWORD"])
        except TwoFactorRequiredError as challenge:
            await client.verify_two_factor(challenge.temp_token, os.environ["NOVACRON_OTP"])

        vm = await client.create_vm(CreateVMRequest(name="web-1", vcpus=1, memory_mb=512, disk_size_gb=2))
        await client.power_vm(vm.id, "start")
        moved = await client.migrate_vm(vm.id, "node-b")
        print(moved.node_id, moved.warnings)

        backups = await client.list_backups(vm.id)
        print(len(backups), backups.truncated)


asyncio.run(main())
```

| Area | Methods |
|---|---|
| Session | `health`, `info`, `login`, `verify_two_factor`, `refresh`, `logout`, `me` |
| VMs | `list_vms`, `get_vm`, `create_vm`, `power_vm` (`start`, `stop`, `pause`, `resume`, `restart`), `migrate_vm`, `get_vm_metrics`, `delete_vm` |
| Images, backups | `list_images`, `create_backup`, `list_backups`, `get_backup`, `restore_backup`, `delete_backup` |
| Transfers | `submit_transfer`, `list_transfers`, `get_transfer` |

The client's `timeout` (default 30 s) bounds each request; creating, powering,
deleting, migrating and restoring a VM wait up to 2-10 minutes, or the
`timeout=` given to the call. Errors derive from `NovaCronError`:
`ValidationError` (400/422), `AuthenticationError` (401),
`PermissionDeniedError` (403), `ResourceNotFoundError` (404), `ConflictError`
(409), `APIError` for other statuses, `TwoFactorRequiredError` from `login` and
`TransportError` when the server is unreachable or too slow.

## TypeScript

```typescript
import { FabricAPIError, FabricClient, MarketplaceClient } from '@novacron/dwcp-sdk';

async function main(): Promise<void> {
  const config = {
    baseUrl: 'http://127.0.0.1:8090',
    email: 'admin@example.com',
    password: process.env.NOVACRON_PASSWORD ?? '',
  };
  const fabric = new FabricClient(config);
  const nodes = await fabric.listNodes();
  const { job_id } = await fabric.submitJob({ command: '/bin/echo', args: ['hello'] });
  console.log(nodes.length, (await fabric.getJob(job_id)).status);

  const market = new MarketplaceClient(config);
  const [offer] = await market.listOffers({ sort: 'price' });
  if (offer) {
    const order = await market.createOrder({
      offer_id: offer.id,
      name: 'worker',
      vcpus: 1,
      memory_mb: 512,
      disk_size_gb: 2,
    });
    console.log(order.status, order.vm_id);
  }
}

main().catch((error) => {
  console.error(error instanceof FabricAPIError ? `HTTP ${error.status}: ${error.message}` : error);
  process.exit(1);
});
```

| Client | Methods |
|---|---|
| `FabricClient` | `login`, `listNodes`, `submitJob`, `getJob`, `listJobs`, `cancelJob`, `submitTransfer`, `listTransfers`, `getTransfer`, `usageSummary`, `listInvoices`, `getInvoice` |
| `MarketplaceClient` | `login`, `listOffers`, `getOffer`, `createOrder`, `listOrders`, `cancelOrder`, `earnings` |

A client logs in with `email` and `password` on its first call; accounts with
two-factor authentication pass a `token` instead. Requests time out after
`requestTimeout` (default 60 s); job submit and cancel and order create and
cancel wait at least 2 minutes, or their own `timeout` argument. Errors extend
`DWCPError`: `AuthenticationError` (401 or no credentials), `FabricAPIError`
(any other non-2xx answer, with `status` and `body`), `TimeoutError` and
`ConnectionError`.
