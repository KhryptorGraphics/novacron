"""Client behaviour against recorded api-server answers (httpx.MockTransport)."""

import json

import httpx
import pytest

from novacron import (
    AuthenticationError,
    ConflictError,
    CreateVMRequest,
    NovaCronClient,
    PermissionDeniedError,
    ResourceNotFoundError,
    TransportError,
    TwoFactorRequiredError,
)

LOGIN = {"token": "tok-1", "refreshToken": "ref-1", "expiresAt": "2026-12-06T00:00:00Z",
         "user": {"id": "u1", "email": "a@b.c", "role": "admin", "roles": ["admin"],
                  "tenant_id": "org-1", "status": "active", "two_factor_enabled": False},
         "admission": {}, "memberships": []}
VM_ROW = {"id": "vm-1", "name": "web", "state": "stopped", "status": "stopped", "vcpus": 2,
          "memory_mb": 512, "disk_gb": 10, "node_id": None, "organization_id": "org-1",
          "created_at": "2026-12-05T10:00:00Z", "updated_at": "2026-12-05T10:00:00Z"}


def client_for(handler):
    return NovaCronClient("http://api.test:8090", transport=httpx.MockTransport(handler))


async def test_login_adopts_token_and_sends_bearer():
    seen = []

    def handler(request: httpx.Request):
        seen.append(request)
        if request.url.path == "/api/auth/login":
            return httpx.Response(200, json=LOGIN)
        return httpx.Response(200, json={"vms": [VM_ROW], "limit": 1000, "offset": 0, "has_more": False})

    async with client_for(handler) as client:
        session = await client.login("a@b.c", "pw")
        vms = await client.list_vms()

    assert json.loads(seen[0].content) == {"email": "a@b.c", "password": "pw"}
    assert session.refresh_token == "ref-1" and session.user.roles == ["admin"]
    assert seen[1].url.path == "/api/v1/vms"
    assert seen[1].headers["Authorization"] == "Bearer tok-1"
    assert vms[0].id == "vm-1" and vms[0].node_id is None and vms[0].vcpus == 2


async def test_list_vms_reads_every_page():
    queries = []
    rows = [dict(VM_ROW, id=f"vm-{i}") for i in range(5)]

    def handler(request: httpx.Request):
        queries.append(dict(request.url.params))
        offset = int(request.url.params["offset"])
        page = rows[offset:offset + 3]  # the fake pages at 3 whatever the limit
        return httpx.Response(200, json={"vms": page, "limit": 3, "offset": offset,
                                         "has_more": offset + len(page) < len(rows)})

    async with client_for(handler) as client:
        vms = await client.list_vms()

    assert [vm.id for vm in vms] == [f"vm-{i}" for i in range(5)]
    assert queries == [{"limit": "1000", "offset": "0"}, {"limit": "1000", "offset": "3"}]


async def test_list_vms_stops_on_empty_page():
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(200, json={"vms": [], "limit": 1000, "offset": 0, "has_more": True})

    async with client_for(handler) as client:
        assert await client.list_vms() == []
    assert len(calls) == 1


async def test_login_by_username_and_two_factor_challenge():
    bodies = []

    def handler(request):
        bodies.append(json.loads(request.content))
        return httpx.Response(200, json={"requires_2fa": True, "temp_token": "tmp"})

    async with client_for(handler) as client:
        with pytest.raises(TwoFactorRequiredError) as err:
            await client.login("admin", "pw")
    assert bodies == [{"username": "admin", "password": "pw"}]
    assert err.value.temp_token == "tmp"


async def test_refresh_rotates_and_logout_revokes():
    calls = []

    def handler(request):
        calls.append((request.url.path, json.loads(request.content or b"{}")))
        if request.url.path == "/api/auth/refresh":
            return httpx.Response(200, json={**LOGIN, "token": "tok-2", "refreshToken": "ref-2"})
        return httpx.Response(200, json=LOGIN if request.url.path.endswith("login") else {"success": True})

    async with client_for(handler) as client:
        with pytest.raises(ValueError):
            await client.refresh()
        await client.login("a@b.c", "pw")
        await client.refresh()
        assert client.token == "tok-2"
        await client.logout()
        assert client.token is None and client.refresh_token is None
    assert calls[1] == ("/api/auth/refresh", {"refreshToken": "ref-1"})
    assert calls[2] == ("/api/auth/logout", {"refreshToken": "ref-2"})


@pytest.mark.parametrize("status,body,exc", [
    (401, {"error": "invalid token"}, AuthenticationError),
    (403, {"error": "insufficient role"}, PermissionDeniedError),
    (404, {"error": "vm not found"}, ResourceNotFoundError),
    (409, {"message": "backup running"}, ConflictError),
])
async def test_errors_carry_server_reason(status, body, exc):
    async with client_for(lambda r: httpx.Response(status, json=body)) as client:
        with pytest.raises(exc) as err:
            await client.get_vm("vm-1")
    assert err.value.status_code == status
    assert err.value.message == (body.get("error") or body.get("message"))


async def test_create_power_delete_and_metrics():
    seen = []

    def handler(request):
        seen.append((request.method, request.url.path, request.content))
        if request.method == "POST" and request.url.path == "/api/v1/vms":
            return httpx.Response(201, json={**VM_ROW, "placed_on": "node-a", "placed_by": "lars"})
        if request.url.path.endswith("/start"):
            return httpx.Response(200, json={"id": "vm-1", "state": "running"})
        if request.url.path.endswith("/metrics"):
            return httpx.Response(204)
        return httpx.Response(200, json={"id": "vm-1", "status": "deleted"})

    async with client_for(handler) as client:
        vm = await client.create_vm(CreateVMRequest(name="web", vcpus=2, memory_mb=512,
                                                    pci_devices=["0000:01:00.0"]))
        power = await client.power_vm(vm.id, "start")
        assert await client.get_vm_metrics(vm.id) is None
        await client.delete_vm(vm.id)
        with pytest.raises(ValueError):
            await client.power_vm(vm.id, "reboot")

    assert json.loads(seen[0][2]) == {"name": "web", "vcpus": 2, "memory_mb": 512,
                                      "pci_devices": ["0000:01:00.0"]}
    assert vm.placed_on == "node-a" and power.state == "running"
    assert seen[3][:2] == ("DELETE", "/api/v1/vms/vm-1")


async def test_ids_are_path_escaped_and_backups_decoded():
    paths = []

    def handler(request):
        paths.append(request.url.raw_path.decode())
        return httpx.Response(200, json={"backups": [{"id": "b1", "vm_id": "vm/1", "vm_name": "web",
                                                       "node_id": "n", "status": "completed",
                                                       "size_bytes": 5, "completed_at": None}],
                                         "limit": 10000, "truncated": True})

    async with client_for(handler) as client:
        backups = await client.list_backups("vm/1")
    assert paths == ["/api/v1/vms/vm%2F1/backups?limit=10000"]
    assert backups.truncated and len(backups) == 1
    assert backups[0].status == "completed" and backups[0].size_bytes == 5


async def test_transfers_submit_and_follow():
    seen = []

    def handler(request):
        seen.append((request.method, request.url.path, request.content))
        if request.method == "POST":
            return httpx.Response(202, json={"transfer_id": "t1", "status": "queued", "eta_seconds": None,
                                             "queue_position": 1, "compression": "none",
                                             "decision_inputs": {"link_measured": False}})
        record = {"transfer_id": "t1", "status": "completed", "measured_bps": 1048576.5}
        if request.url.path == "/api/transfers":
            return httpx.Response(200, json={"transfers": [record]})
        return httpx.Response(200, json=record)

    async with client_for(handler) as client:
        submission = await client.submit_transfer("vm-1", "node-b", compression_override="none")
        listed = await client.list_transfers()
        one = await client.get_transfer("t1")

    assert json.loads(seen[0][2]) == {"kind": "migration", "vm_id": "vm-1", "target_node": "node-b",
                                      "compression_override": "none"}
    assert [entry[:2] for entry in seen[1:]] == [("GET", "/api/transfers"), ("GET", "/api/transfers/t1")]
    assert submission.status == "queued" and submission.eta_seconds is None and submission.queue_position == 1
    assert listed[0].measured_bps == 1048576.5 and one.transfer_id == "t1"


class SlowServer(httpx.AsyncBaseTransport):
    """Answers after ``seconds``, timing out the way a real transport would."""

    def __init__(self, seconds):
        self.seconds = seconds

    async def handle_async_request(self, request):
        limit = request.extensions["timeout"]["read"]
        if limit is not None and limit < self.seconds:
            raise httpx.ReadTimeout("timed out", request=request)
        return httpx.Response(200, json={"id": "vm-1", "name": "web", "state": "migrated", "node_id": "fab-b"})


async def test_slow_calls_outlast_the_client_timeout():
    async with NovaCronClient("http://api.test:8090", transport=SlowServer(120)) as client:
        assert (await client.migrate_vm("vm-1", "fab-b")).node_id == "fab-b"
        with pytest.raises(TransportError):
            await client.migrate_vm("vm-1", "fab-b", timeout=60)
        with pytest.raises(TransportError):
            await client.get_vm("vm-1")


async def test_unreachable_server_is_transport_error():
    def handler(request):
        raise httpx.ConnectError("refused", request=request)

    async with client_for(handler) as client:
        with pytest.raises(TransportError):
            await client.health()


def test_rejects_non_http_url():
    with pytest.raises(ValueError):
        NovaCronClient("ftp://x")
