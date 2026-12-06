"""Load joblib artifacts written by the AI engine services.

A model file is a one-line ASCII header followed by a joblib pickle::

    NOVACRON <payload_type>[ hmac-sha256=<hex>]\\n<joblib bytes>

Unpickling runs code, so a loader must only open files the engine wrote.
When ``ML_MODEL_SIGNING_KEY`` is set, every file is written with an
HMAC-SHA256 over the payload type and the pickle, and a file whose tag is
missing or wrong is refused before ``joblib.load`` runs. Without a key the
model directory itself is the trust boundary (only the engine's user may
write it); production settings require the key.
"""

from __future__ import annotations

import hashlib
import hmac
import io
import logging
import re
from pathlib import Path
from typing import Any, Callable, Dict, Mapping, Optional, Tuple, TypeVar

import joblib

logger = logging.getLogger(__name__)

T = TypeVar("T")

PAYLOAD_TYPE_KEY = "payload_type"
_MAGIC = b"NOVACRON "
_TYPE_RE = re.compile(r"^[a-z][a-z0-9_]*$")
_SIG_PREFIX = "hmac-sha256="
_SIG_RE = re.compile(r"^[0-9a-f]{64}$")


class PayloadTypeMismatch(ValueError):
    """A model file is missing its type tag or belongs to another service."""


class ModelSignatureError(ValueError):
    """A model file is unsigned or its signature does not match the key."""


def _signing_key() -> Optional[bytes]:
    """The configured ML_MODEL_SIGNING_KEY, or None when unset."""
    from ..config import get_settings

    key = get_settings().ml.model_signing_key
    return key.encode("utf-8") if key else None


def _signature(key: bytes, payload_type: str, body: bytes) -> str:
    mac = hmac.new(key, payload_type.encode("ascii") + b"\n", hashlib.sha256)
    mac.update(body)
    return mac.hexdigest()


def dump_typed_model(filepath: str, payload_type: str, model_data: Mapping[str, Any]) -> None:
    """Write ``model_data`` with a declared service type.

    The type is on the first line so a loader can reject another service's
    file before unpickling it. The same value is stored inside the payload.
    With a signing key the header also carries the file's HMAC.
    """
    _require_payload_type(payload_type)
    stamped = dict(model_data)
    stamped[PAYLOAD_TYPE_KEY] = payload_type
    buffer = io.BytesIO()
    joblib.dump(stamped, buffer)
    body = buffer.getvalue()
    header = payload_type
    key = _signing_key()
    if key:
        header += " " + _SIG_PREFIX + _signature(key, payload_type, body)
    Path(filepath).write_bytes(_MAGIC + header.encode("ascii") + b"\n" + body)


def _read_header(filepath: str | Path) -> Tuple[Optional[str], Optional[str]]:
    """Return (payload_type, signature) from the first line; Nones when absent."""
    path = Path(filepath)
    with path.open("rb") as handle:
        magic = handle.read(len(_MAGIC))
        if magic != _MAGIC:
            return None, None
        line = handle.readline(256)
    try:
        fields = line.decode("ascii").split()
    except UnicodeDecodeError:
        return None, None
    if not fields or not _TYPE_RE.fullmatch(fields[0]) or len(fields) > 2:
        return None, None
    signature = None
    if len(fields) == 2:
        tag = fields[1]
        if not tag.startswith(_SIG_PREFIX) or not _SIG_RE.fullmatch(tag[len(_SIG_PREFIX):]):
            return None, None
        signature = tag[len(_SIG_PREFIX):]
    return fields[0], signature


def read_payload_type(filepath: str | Path) -> str | None:
    """Return the type tag, or None when the file has no tag.

    Only the first line is read. The pickled body is left untouched.
    """
    return _read_header(filepath)[0]


def load_typed_model(filepath: str, expected_type: str) -> dict:
    """Unpickle a model file after its type tag (and signature) check out."""
    _require_payload_type(expected_type)
    found, signature = _read_header(filepath)
    if found != expected_type:
        raise PayloadTypeMismatch(
            f"{Path(filepath).name}: payload_type {found!r} != {expected_type!r}"
        )
    raw = Path(filepath).read_bytes()
    newline = raw.find(b"\n")
    body = raw[newline + 1 :]
    key = _signing_key()
    if key:
        if signature is None:
            raise ModelSignatureError(
                f"{Path(filepath).name}: unsigned model file refused (ML_MODEL_SIGNING_KEY is set)"
            )
        if not hmac.compare_digest(signature, _signature(key, expected_type, body)):
            raise ModelSignatureError(f"{Path(filepath).name}: signature does not match")
    payload = joblib.load(io.BytesIO(body))
    inner = payload.get(PAYLOAD_TYPE_KEY) if isinstance(payload, dict) else None
    if inner != expected_type:
        raise PayloadTypeMismatch(
            f"{Path(filepath).name}: payload_type {inner!r} != {expected_type!r}"
        )
    return payload


def load_stored_models(
    storage_path: str,
    factory: Callable[[str], T],
    loader_name: str,
) -> Dict[str, T]:
    """Load ``*.joblib`` files whose type tag is ``loader_name``.

    A file for another service, or a file with no type tag, is skipped before
    it is unpickled. Insertion order is modification time, oldest first.
    """
    _require_payload_type(loader_name)
    loaded: Dict[str, T] = {}
    root = Path(storage_path) if storage_path else None
    if root is None or not root.is_dir():
        logger.info("%s: model directory %s is not present", loader_name, storage_path)
        return loaded

    paths = sorted(root.glob("*.joblib"), key=lambda path: path.stat().st_mtime)
    for path in paths:
        found = read_payload_type(path)
        if found != loader_name:
            logger.warning(
                "%s: skipped %s (PayloadTypeMismatch: payload_type %r != %r)",
                loader_name,
                path.name,
                found,
                loader_name,
            )
            continue
        model_id = path.stem
        model = factory(model_id)
        try:
            model.load_model(str(path))
        except Exception as exc:
            logger.warning(
                "%s: skipped %s (%s: %s)",
                loader_name,
                path.name,
                type(exc).__name__,
                exc,
            )
            continue
        if not getattr(model, "is_trained", False):
            logger.warning("%s: skipped %s (model did not become ready)", loader_name, path.name)
            continue
        metadata = getattr(model, "metadata", None)
        stored_id = getattr(metadata, "model_id", None) or model_id
        loaded[stored_id] = model

    if loaded:
        logger.info("%s: loaded %d model(s) from %s", loader_name, len(loaded), root)
    return loaded


def _require_payload_type(payload_type: str) -> None:
    if not isinstance(payload_type, str) or not _TYPE_RE.fullmatch(payload_type):
        raise ValueError(f"invalid payload_type {payload_type!r}")
