"""Errors raised by the NovaCron SDK."""

from typing import Optional


class NovaCronError(Exception):
    """Base class of every SDK error."""


class TransportError(NovaCronError):
    """The request did not reach the server or the answer was unreadable."""


class APIError(NovaCronError):
    """The server answered with a non-2xx status.

    ``message`` is the server's reason (``{"error": ...}`` or
    ``{"message": ...}``), or the raw body when it carried neither.
    """

    def __init__(self, status_code: int, message: str = ""):
        self.status_code = status_code
        self.message = message
        super().__init__(f"HTTP {status_code}: {message}" if message else f"HTTP {status_code}")


class ValidationError(APIError):
    """400 or 422: the request was malformed or failed validation."""


class AuthenticationError(APIError):
    """401: missing, expired or revoked credentials."""


class PermissionDeniedError(APIError):
    """403: the caller's role does not allow the action."""


class ResourceNotFoundError(APIError):
    """404. The server also answers 404 for resources of another organization."""


class ConflictError(APIError):
    """409: the resource is in a state that forbids the action."""


class TwoFactorRequiredError(NovaCronError):
    """The login needs a second factor; pass ``temp_token`` to ``verify_two_factor``."""

    def __init__(self, temp_token: str):
        self.temp_token = temp_token
        super().__init__("two-factor code required (call verify_two_factor)")


_BY_STATUS = {
    400: ValidationError,
    401: AuthenticationError,
    403: PermissionDeniedError,
    404: ResourceNotFoundError,
    409: ConflictError,
    422: ValidationError,
}


def error_for_status(status_code: int, message: str) -> APIError:
    """The most specific APIError subclass for an HTTP status."""
    cls: Optional[type] = _BY_STATUS.get(status_code)
    return (cls or APIError)(status_code, message)
