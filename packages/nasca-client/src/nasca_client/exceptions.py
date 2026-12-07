"""Typed exceptions raised by `RemoteNascaDB` and the `nasca-client` CLI."""

from __future__ import annotations


class NascaRemoteError(RuntimeError):
    """Base error for remote Nasca API failures."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class NascaAuthError(NascaRemoteError):
    """Raised on HTTP 401/403 authentication or authorization failures."""


class NascaValidationError(NascaRemoteError, ValueError):
    """Raised on client-side input errors or HTTP 400/422 validation failures."""


class NascaPayloadTooLargeError(NascaRemoteError):
    """Raised on HTTP 413 when request loci/body or response exceeds server limits."""


class NascaRateLimitError(NascaRemoteError):
    """Raised on HTTP 429 when an IP or API-key rate/batch quota is exceeded."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int = 429,
        retry_after: float | None = None,
    ) -> None:
        super().__init__(message, status_code=status_code)
        self.retry_after = retry_after


class NascaServerBusyError(NascaRemoteError):
    """Raised on HTTP 503 when the server job queue or interactive lane is saturated."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int = 503,
        retry_after: float | None = None,
    ) -> None:
        super().__init__(message, status_code=status_code)
        self.retry_after = retry_after


class NascaJobFailedError(NascaRemoteError):
    """Raised when an asynchronous server job finishes with `failed` or `expired` status."""


class NascaTimeoutError(NascaRemoteError, TimeoutError):
    """Raised when polling an asynchronous job exceeds `max_wait` or HTTP times out."""
