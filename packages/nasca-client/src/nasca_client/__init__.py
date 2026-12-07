"""Pure-Python client and result models for querying remote Nasca servers."""

from __future__ import annotations

from nasca_client.client import RemoteNascaDB
from nasca_client.exceptions import (
    NascaAuthError,
    NascaJobFailedError,
    NascaPayloadTooLargeError,
    NascaRateLimitError,
    NascaRemoteError,
    NascaServerBusyError,
    NascaTimeoutError,
    NascaValidationError,
)
from nasca_client.results import (
    ProfileResult,
    QueryResult,
    build_profile_result,
    build_query_result,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "RemoteNascaDB",
    "QueryResult",
    "ProfileResult",
    "build_query_result",
    "build_profile_result",
    "NascaRemoteError",
    "NascaAuthError",
    "NascaValidationError",
    "NascaPayloadTooLargeError",
    "NascaRateLimitError",
    "NascaServerBusyError",
    "NascaJobFailedError",
    "NascaTimeoutError",
]
