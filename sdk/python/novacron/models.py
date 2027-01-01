"""Typed views of the api-server's JSON answers.

Each ``from_dict`` ignores keys it does not know, so a newer server that adds
fields does not break an older SDK.
"""

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Iterable, List, Optional


def _drop_none(values: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in values.items() if v is not None}


@dataclass
class User:
    id: str
    email: str
    role: str = ""
    roles: List[str] = field(default_factory=list)
    tenant_id: str = ""
    status: str = ""
    two_factor_enabled: bool = False

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "User":
        return cls(
            id=str(data.get("id", "")),
            email=data.get("email", ""),
            role=data.get("role", ""),
            roles=list(data.get("roles") or []),
            tenant_id=data.get("tenant_id", ""),
            status=data.get("status", ""),
            two_factor_enabled=bool(data.get("two_factor_enabled", False)),
        )


@dataclass
class Session:
    """One login: the access token, its refresh token and expiry (RFC 3339)."""

    token: str
    refresh_token: str
    expires_at: str
    user: User

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Session":
        return cls(
            token=data.get("token", ""),
            refresh_token=data.get("refreshToken", ""),
            expires_at=data.get("expiresAt", ""),
            user=User.from_dict(data.get("user") or {}),
        )


@dataclass
class Me:
    """GET /api/auth/me: the caller and the server-side session."""

    user: User
    session_id: Optional[str] = None
    session_expires_at: Optional[str] = None

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Me":
        session = data.get("session") or {}
        return cls(
            user=User.from_dict(data.get("user") or {}),
            session_id=session.get("id"),
            session_expires_at=session.get("expiresAt"),
        )


@dataclass
class VM:
    """A virtual machine. ``node_id`` / ``organization_id`` are None when
    unplaced / unattributed; ``state`` is reconciled with the hypervisor."""

    id: str
    name: str
    state: str
    vcpus: int = 0
    memory_mb: int = 0
    disk_gb: int = 0
    node_id: Optional[str] = None
    organization_id: Optional[str] = None
    created_at: Optional[str] = None
    updated_at: Optional[str] = None
    # Set on the create answer: the chosen node and the policy that chose it.
    placed_on: Optional[str] = None
    placed_by: Optional[str] = None
    # Set on the backup-restore answer.
    restored_from: Optional[str] = None

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "VM":
        return cls(
            id=data["id"],
            name=data.get("name", ""),
            state=data.get("state") or data.get("status") or "unknown",
            vcpus=int(data.get("vcpus") or 0),
            memory_mb=int(data.get("memory_mb") or 0),
            disk_gb=int(data.get("disk_gb") or 0),
            node_id=data.get("node_id"),
            organization_id=data.get("organization_id"),
            created_at=data.get("created_at"),
            updated_at=data.get("updated_at"),
            placed_on=data.get("placed_on"),
            placed_by=data.get("placed_by"),
            restored_from=data.get("restored_from"),
        )


@dataclass
class CreateVMRequest:
    """A new KVM guest. Empty ``node_id`` lets the cluster scheduler place it;
    ``image`` is a file name from ``list_images`` (empty boots a blank disk).
    ``pci_devices`` passes host PCI devices (BDFs such as ``0000:01:00.0``)
    through: admins only, each in the creating node's NOVACRON_PCI_ALLOWLIST.
    Needs the operator role or above."""

    name: str
    vcpus: Optional[int] = None
    memory_mb: Optional[int] = None
    disk_size_gb: Optional[int] = None
    image: Optional[str] = None
    node_id: Optional[str] = None
    network_id: Optional[str] = None
    pci_devices: Optional[List[str]] = None

    def to_dict(self) -> Dict[str, Any]:
        return _drop_none(asdict(self))


@dataclass
class PowerResult:
    """The answer of a power action."""

    id: str
    state: str

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "PowerResult":
        return cls(id=data.get("id", ""), state=data.get("state", ""))


@dataclass
class MigrateResult:
    """A completed migration. ``warnings`` carries the server's notice when
    the target's CPU architecture differs."""

    id: str
    state: str
    node_id: str
    warnings: List[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "MigrateResult":
        return cls(id=data.get("id", ""), state=data.get("state", ""),
                   node_id=data.get("node_id", ""), warnings=list(data.get("warnings") or []))


@dataclass
class VMMetrics:
    """A VM's latest recorded sample, in percent."""

    id: str
    cpu_usage: float
    memory_usage: float

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "VMMetrics":
        return cls(id=data.get("id", ""), cpu_usage=float(data.get("cpu_usage") or 0.0),
                   memory_usage=float(data.get("memory_usage") or 0.0))


@dataclass
class Image:
    """A boot image in a node's image directory."""

    name: str
    size_bytes: int
    format: str

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Image":
        return cls(name=data.get("name", ""), size_bytes=int(data.get("size_bytes") or 0),
                   format=data.get("format", ""))


@dataclass
class Backup:
    """A full-disk copy of a KVM guest taken with the guest paused.
    ``status`` is running, completed or failed; ``path`` is admin-only."""

    id: str
    vm_id: str
    vm_name: str
    node_id: str
    status: str
    size_bytes: int = 0
    sha256: str = ""
    error: str = ""
    organization_id: Optional[str] = None
    created_at: Optional[str] = None
    completed_at: Optional[str] = None
    path: Optional[str] = None

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Backup":
        return cls(
            id=data["id"],
            vm_id=data.get("vm_id", ""),
            vm_name=data.get("vm_name", ""),
            node_id=data.get("node_id", ""),
            status=data.get("status", ""),
            size_bytes=int(data.get("size_bytes") or 0),
            sha256=data.get("sha256", ""),
            error=data.get("error", ""),
            organization_id=data.get("organization_id"),
            created_at=data.get("created_at"),
            completed_at=data.get("completed_at"),
            path=data.get("path"),
        )


class BackupList(List[Backup]):
    """Backups newest first. ``truncated`` is True when more match than the
    server returns at once (10000)."""

    def __init__(self, backups: Iterable[Backup] = (), truncated: bool = False):
        super().__init__(backups)
        self.truncated = truncated


@dataclass
class BackupStarted:
    """The answer of ``create_backup``; the copy continues on the server."""

    backup_id: str
    status: str

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "BackupStarted":
        return cls(backup_id=data.get("backup_id", ""), status=data.get("status", ""))


@dataclass
class TransferSubmission:
    """The answer of ``submit_transfer``: ``status`` is running, or queued
    behind others on that link. ``eta_seconds`` is set only for a queued
    transfer on a measured link."""

    transfer_id: str
    status: str
    compression: str = ""
    eta_seconds: Optional[float] = None
    queue_position: int = 0
    decision_inputs: Dict[str, Any] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TransferSubmission":
        return cls(
            transfer_id=data.get("transfer_id", ""),
            status=data.get("status", ""),
            compression=data.get("compression", ""),
            eta_seconds=data.get("eta_seconds"),
            queue_position=int(data.get("queue_position") or 0),
            decision_inputs=data.get("decision_inputs") or {},
            warnings=list(data.get("warnings") or []),
        )


@dataclass
class Transfer:
    """One admitted migration. ``measured_bps`` is in bytes per second and set
    once it completes; ``error`` says why a failed one failed."""

    transfer_id: str
    status: str
    kind: str = ""
    vm_id: str = ""
    target_node: str = ""
    migration_type: Optional[str] = None
    compression: str = ""
    bytes_total: int = 0
    bytes_moved: int = 0
    measured_bps: float = 0.0
    eta_seconds: Optional[float] = None
    queue_position: int = 0
    error: str = ""
    decision_inputs: Dict[str, Any] = field(default_factory=dict)
    created_at: Optional[str] = None
    started_at: Optional[str] = None
    finished_at: Optional[str] = None

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Transfer":
        return cls(
            transfer_id=data["transfer_id"],
            status=data.get("status", ""),
            kind=data.get("kind", ""),
            vm_id=data.get("vm_id", ""),
            target_node=data.get("target_node", ""),
            migration_type=data.get("migration_type"),
            compression=data.get("compression", ""),
            bytes_total=int(data.get("bytes_total") or 0),
            bytes_moved=int(data.get("bytes_moved") or 0),
            measured_bps=float(data.get("measured_bps") or 0.0),
            eta_seconds=data.get("eta_seconds"),
            queue_position=int(data.get("queue_position") or 0),
            error=data.get("error", ""),
            decision_inputs=data.get("decision_inputs") or {},
            created_at=data.get("created_at"),
            started_at=data.get("started_at"),
            finished_at=data.get("finished_at"),
        )
