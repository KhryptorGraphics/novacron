"""Async client of the NovaCron api-server REST API (backend/cmd/api-server).

    async with NovaCronClient("http://10.0.0.5:8090") as client:
        await client.login("admin@example.com", password)
        vms = await client.list_vms()

Every method raises an ``APIError`` subclass when the server rejects a
request (``ResourceNotFoundError`` for 404, ``PermissionDeniedError`` for 403,
...); ``.message`` is the server's reason.
"""

from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import quote, urlsplit

import httpx

from .exceptions import (
    TransportError,
    TwoFactorRequiredError,
    error_for_status,
)
from .models import (
    VM,
    Backup,
    BackupStarted,
    CreateVMRequest,
    Image,
    Me,
    MigrateResult,
    PowerResult,
    Session,
    VMMetrics,
)

VM_BASE = "/api/v1/vms"
BACKUP_BASE = "/api/v1/backups"
POWER_ACTIONS = ("start", "stop", "pause", "resume", "restart")
_MAX_ERROR_BODY = 64 * 1024
VM_PAGE_LIMIT = 1000  # largest ?limit= GET /api/v1/vms accepts


def _escape(identifier: str) -> str:
    return quote(identifier, safe="")


class NovaCronClient:
    """One api-server. Use as an async context manager or call ``aclose``."""

    def __init__(
        self,
        base_url: str,
        token: Optional[str] = None,
        timeout: float = 30.0,
        transport: Optional[httpx.AsyncBaseTransport] = None,
    ):
        parts = urlsplit(base_url)
        if parts.scheme not in ("http", "https") or not parts.netloc:
            raise ValueError(f"invalid server URL {base_url!r}: want http://host:port or https://host:port")
        self.base_url = base_url.rstrip("/")
        self.token = token
        self.refresh_token: Optional[str] = None
        self.expires_at: Optional[str] = None
        self._http = httpx.AsyncClient(base_url=self.base_url, timeout=timeout, transport=transport)

    async def __aenter__(self) -> "NovaCronClient":
        return self

    async def __aexit__(self, *_exc: Any) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        await self._http.aclose()

    async def _request(
        self,
        method: str,
        path: str,
        json: Any = None,
        params: Optional[Dict[str, str]] = None,
    ) -> Tuple[int, Any]:
        """Send one request; return (status, decoded JSON or None for no body)."""
        headers = {"Accept": "application/json"}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        try:
            response = await self._http.request(method, path, json=json, params=params, headers=headers)
        except httpx.HTTPError as exc:
            raise TransportError(f"{method} {path}: {exc}") from exc
        if not 200 <= response.status_code <= 299:
            raise error_for_status(response.status_code, _error_message(response))
        if response.status_code == 204 or not response.content:
            return response.status_code, None
        try:
            return response.status_code, response.json()
        except ValueError as exc:
            raise TransportError(f"{method} {path}: answer is not JSON") from exc

    # --- health -----------------------------------------------------------

    async def health(self) -> Dict[str, Any]:
        """GET /health (no login needed)."""
        return (await self._request("GET", "/health"))[1]

    async def info(self) -> Dict[str, Any]:
        """GET /api/info: service metadata and enabled login providers."""
        return (await self._request("GET", "/api/info"))[1]

    # --- sessions ---------------------------------------------------------

    async def login(self, user: str, password: str) -> Session:
        """Exchange an email (or username) and password for a session the
        client then uses. Raises ``TwoFactorRequiredError`` for 2FA accounts."""
        body = {"password": password, ("email" if "@" in user else "username"): user}
        _, data = await self._request("POST", "/api/auth/login", json=body)
        if data.get("requires_2fa"):
            raise TwoFactorRequiredError(data.get("temp_token", ""))
        return self._adopt(data)

    async def verify_two_factor(self, temp_token: str, code: str, backup_code: bool = False) -> Session:
        """Complete a login that raised ``TwoFactorRequiredError``."""
        _, data = await self._request("POST", "/api/auth/2fa/verify-login", json={
            "temp_token": temp_token, "code": code, "is_backup_code": backup_code})
        return self._adopt(data)

    async def refresh(self) -> Session:
        """Renew the session. The server rotates the refresh token; the old
        one stops working (reusing it revokes the session)."""
        if not self.refresh_token:
            raise ValueError("no refresh token: log in first")
        _, data = await self._request("POST", "/api/auth/refresh", json={"refreshToken": self.refresh_token})
        return self._adopt(data)

    async def logout(self) -> None:
        """Revoke the session on the server and forget its tokens."""
        if self.refresh_token:
            await self._request("POST", "/api/auth/logout", json={"refreshToken": self.refresh_token})
        self.token = self.refresh_token = self.expires_at = None

    async def me(self) -> Me:
        return Me.from_dict((await self._request("GET", "/api/auth/me"))[1])

    def _adopt(self, data: Dict[str, Any]) -> Session:
        session = Session.from_dict(data or {})
        if not session.token:
            raise TransportError("the server answered without a token")
        self.token, self.refresh_token, self.expires_at = (
            session.token, session.refresh_token, session.expires_at)
        return session

    # --- virtual machines -------------------------------------------------

    async def _list_all(self, path: str, key: str, limit: int,
                        params: Optional[Dict[str, str]] = None) -> List[Dict[str, Any]]:
        """Walk a paged list ({key: [...], "limit", "offset", "has_more"}) from
        offset 0 until has_more is false or a page is empty."""
        items: List[Dict[str, Any]] = []
        while True:
            query = dict(params or {}, limit=str(limit), offset=str(len(items)))
            _, data = await self._request("GET", path, params=query)
            page = (data or {}).get(key) or []
            items.extend(page)
            if not page or not (data or {}).get("has_more"):
                return items

    async def list_vms(self) -> List[VM]:
        """Every VM visible to the caller, newest first (all pages)."""
        return [VM.from_dict(item) for item in await self._list_all(VM_BASE, "vms", VM_PAGE_LIMIT)]

    async def get_vm(self, vm_id: str) -> VM:
        return VM.from_dict((await self._request("GET", f"{VM_BASE}/{_escape(vm_id)}"))[1])

    async def create_vm(self, request: CreateVMRequest) -> VM:
        """Create a VM; it is created stopped (start it with ``power_vm``)."""
        return VM.from_dict((await self._request("POST", VM_BASE, json=request.to_dict()))[1])

    async def delete_vm(self, vm_id: str) -> None:
        """Delete a VM and its disk."""
        await self._request("DELETE", f"{VM_BASE}/{_escape(vm_id)}")

    async def power_vm(self, vm_id: str, action: str) -> PowerResult:
        """Run start, stop, pause, resume or restart; returns the new state."""
        if action not in POWER_ACTIONS:
            raise ValueError(f"unknown power action {action!r}; want one of {POWER_ACTIONS}")
        _, data = await self._request("POST", f"{VM_BASE}/{_escape(vm_id)}/{action}")
        return PowerResult.from_dict(data)

    async def migrate_vm(self, vm_id: str, target_node: str) -> MigrateResult:
        """Move a VM to another fabric node and wait for the move to end
        (live for a running guest). Give the client a timeout of minutes."""
        _, data = await self._request("POST", f"{VM_BASE}/{_escape(vm_id)}/migrate",
                                      json={"target_node": target_node})
        return MigrateResult.from_dict(data)

    async def get_vm_metrics(self, vm_id: str) -> Optional[VMMetrics]:
        """The VM's latest sample, or None when none has been recorded yet."""
        _, data = await self._request("GET", f"{VM_BASE}/{_escape(vm_id)}/metrics")
        return VMMetrics.from_dict(data) if data is not None else None

    # --- images -----------------------------------------------------------

    async def list_images(self, node_id: Optional[str] = None) -> List[Image]:
        """Boot images of a fabric node (default: the node the client talks to)."""
        params = {"node_id": node_id} if node_id else None
        _, data = await self._request("GET", "/api/images", params=params)
        return [Image.from_dict(item) for item in (data or {}).get("images") or []]

    # --- backups ----------------------------------------------------------

    async def create_backup(self, vm_id: str) -> BackupStarted:
        _, data = await self._request("POST", f"{VM_BASE}/{_escape(vm_id)}/backups")
        return BackupStarted.from_dict(data)

    async def list_backups(self, vm_id: Optional[str] = None) -> List[Backup]:
        """The caller's backups, newest first; ``vm_id`` narrows to one VM."""
        path = f"{VM_BASE}/{_escape(vm_id)}/backups" if vm_id else BACKUP_BASE
        _, data = await self._request("GET", path)
        return [Backup.from_dict(item) for item in (data or {}).get("backups") or []]

    async def get_backup(self, backup_id: str) -> Backup:
        return Backup.from_dict((await self._request("GET", f"{BACKUP_BASE}/{_escape(backup_id)}"))[1])

    async def restore_backup(self, backup_id: str, name: str, node_id: Optional[str] = None) -> VM:
        """Create a new VM ``name`` from a completed backup."""
        body = {"name": name}
        if node_id:
            body["node_id"] = node_id
        _, data = await self._request("POST", f"{BACKUP_BASE}/{_escape(backup_id)}/restore", json=body)
        return VM.from_dict(data)

    async def delete_backup(self, backup_id: str) -> None:
        await self._request("DELETE", f"{BACKUP_BASE}/{_escape(backup_id)}")


def _error_message(response: httpx.Response) -> str:
    raw = response.content[:_MAX_ERROR_BODY]
    try:
        body = response.json() if raw == response.content else None
    except ValueError:
        body = None
    if isinstance(body, dict):
        for key in ("error", "message"):
            if isinstance(body.get(key), str) and body[key]:
                return body[key]
    return raw.decode("utf-8", "replace").strip()
