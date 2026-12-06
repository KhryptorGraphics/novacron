"""Live check against a running api-server; skipped unless NOVACRON_SDK_LIVE_URL is set."""

import os
import uuid

import pytest

from novacron import CreateVMRequest, NovaCronClient, ResourceNotFoundError

URL = os.environ.get("NOVACRON_SDK_LIVE_URL")
pytestmark = pytest.mark.skipif(not URL, reason="NOVACRON_SDK_LIVE_URL not set (no api-server to talk to)")


async def test_login_list_create_delete():
    async with NovaCronClient(URL) as client:
        health = await client.health()
        assert "status" in health
        session = await client.login(os.environ["NOVACRON_SDK_LIVE_USER"],
                                     os.environ["NOVACRON_SDK_LIVE_PASSWORD"])
        me = await client.me()
        assert me.user.email == session.user.email

        before = {vm.id for vm in await client.list_vms()}
        name = f"sdk-smoke-{uuid.uuid4().hex[:8]}"
        vm = await client.create_vm(CreateVMRequest(name=name, vcpus=1, memory_mb=256, disk_size_gb=1))
        assert vm.name == name and vm.id not in before
        assert (await client.get_vm(vm.id)).name == name
        assert vm.id in {v.id for v in await client.list_vms()}

        await client.delete_vm(vm.id)
        with pytest.raises(ResourceNotFoundError):
            await client.get_vm(vm.id)
        await client.logout()
