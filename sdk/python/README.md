# novacron-sdk (Python)

Async client of the NovaCron api-server REST API (`backend/cmd/api-server`):
sessions, virtual machines, boot images, VM backups and migration transfers.
Fabric jobs, billing and the marketplace are in the Go SDK (`sdk/go/novacron`).

```python
import asyncio
from novacron import NovaCronClient, CreateVMRequest

async def main():
    async with NovaCronClient("http://127.0.0.1:8090") as client:
        await client.login("operator1@novacron.io", "...")
        for vm in await client.list_vms():
            print(vm.id, vm.name, vm.state)
        vm = await client.create_vm(CreateVMRequest(name="web-1", vcpus=1, memory_mb=512))
        await client.power_vm(vm.id, "start")

asyncio.run(main())
```

`list_backups` returns the newest backups, at most 10000; its `truncated`
attribute is true when more exist.

Each request is bounded by the client's `timeout` (30 s). Creating, powering,
deleting, migrating and restoring a VM wait up to 2-10 minutes instead; pass
`timeout=` to the call to change that.

Errors: `ValidationError` (400/422), `AuthenticationError` (401),
`PermissionDeniedError` (403), `ResourceNotFoundError` (404, also for another
organization's resources), `ConflictError` (409), `APIError` otherwise;
`TwoFactorRequiredError` from `login` for 2FA accounts
(`verify_two_factor`), `TransportError` when the server is unreachable.

## Develop

```bash
cd sdk/python
uv venv .venv && VIRTUAL_ENV=.venv uv pip install -e '.[test]'
.venv/bin/python -m pytest -q
# live check against a running api-server (skipped when unset):
NOVACRON_SDK_LIVE_URL=http://127.0.0.1:8090 NOVACRON_SDK_LIVE_USER=admin@novacron.io \
  NOVACRON_SDK_LIVE_PASSWORD=... .venv/bin/python -m pytest -q tests/test_live.py
python -m build    # sdist + wheel in dist/
```
