# @novacron/dwcp-sdk (TypeScript)

Client of the NovaCron api-server REST API (`backend/cmd/api-server`):

- `FabricClient`: fabric nodes, jobs, migration transfers, usage and invoices
- `MarketplaceClient`: offers, orders and operator earnings

VMs and backups are not covered; use the Go (`sdk/go`) or Python
(`sdk/python`) SDK for those. Needs Node.js 18 or later, or a browser; a
`fetch` implementation can be passed as `fetch` in the config.

```ts
import { FabricClient, MarketplaceClient } from '@novacron/dwcp-sdk';

const config = {
  baseUrl: 'http://127.0.0.1:8090',
  email: 'admin@example.com',
  password: process.env.NOVACRON_PASSWORD,
};

const fabric = new FabricClient(config);
const nodes = await fabric.listNodes();
const { job_id } = await fabric.submitJob({ command: '/bin/echo', args: ['hello'] });
const job = await fabric.getJob(job_id);

const market = new MarketplaceClient(config);
const offers = await market.listOffers({ arch: 'x86_64', sort: 'price' });
```

A client logs in with `email` and `password` on its first call, or uses the
`token` you pass instead. Requests time out after `requestTimeout` (60 s);
submitting or cancelling a job and placing or cancelling an order wait at least
2 minutes, or their own `timeout` argument (milliseconds).

Errors, all extending `DWCPError`: `AuthenticationError` (401, or no
credentials), `FabricAPIError` (any other non-2xx answer, with `status` and
`body`), `TimeoutError` and `ConnectionError`.

Submitting a job needs an admin account and sends the
`X-NovaCron-Trusted-Operator` header: the job runs a native command on a fabric
node, sandboxed only where the node enables bubblewrap.

## Develop

```bash
cd sdk/typescript
npm ci --ignore-scripts
npm test
npm run build
```
