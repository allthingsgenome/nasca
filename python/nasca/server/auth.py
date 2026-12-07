"""API key verification, loopback-safe Cloudflare IP extraction, and bounded sliding-window rate limiting."""

from __future__ import annotations

from collections import OrderedDict, deque
from dataclasses import dataclass
import hashlib
import hmac
import ipaddress
import math
import secrets
import threading
import time
from typing import Literal

from fastapi import HTTPException, Request

from nasca.server.config import ApiKeyEntry, AuthConfig, LimitsConfig, RateLimitConfig


CallerTier = Literal["anonymous", "collaborator", "admin"]
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "::1", "::ffff:127.0.0.1", "localhost", "testclient"})


def generate_api_key(prefix: str = "nsc_") -> tuple[str, str]:
    """Generate a random Bearer token and its lowercase SHA-256 hex digest."""
    token = f"{prefix}{secrets.token_urlsafe(32)}"
    digest = hashlib.sha256(token.encode("utf-8")).hexdigest()
    return token, digest


@dataclass(frozen=True)
class CallerContext:
    tier: CallerTier
    principal: str
    key_id: str | None
    client_ip: str
    max_loci: int
    max_total_bp: int
    max_profile_loci: int
    max_profile_total_bp: int
    rpm_limit: int
    batch_per_hour_limit: int


class SlidingWindowLimiter:
    """Thread-safe bounded in-memory sliding-window rate limiter."""

    def __init__(self, *, max_buckets: int = 10_000, prune_interval: int = 256) -> None:
        self._lock = threading.Lock()
        self._max_buckets = max(16, int(max_buckets))
        self._prune_interval = max(1, int(prune_interval))
        self._ops = 0
        # Maps (scope, principal) -> (window_seconds, deque[timestamps])
        self._buckets: OrderedDict[tuple[str, str], tuple[float, deque[float]]] = OrderedDict()

    def _prune_expired_locked(self, now: float) -> None:
        stale_keys: list[tuple[str, str]] = []
        for k, (win, dq) in self._buckets.items():
            cutoff = now - win
            while dq and dq[0] <= cutoff:
                dq.popleft()
            if not dq:
                stale_keys.append(k)
        for k in stale_keys:
            self._buckets.pop(k, None)

    def check_and_record(
        self,
        scope: str,
        principal: str,
        limit: int,
        window_seconds: float,
    ) -> tuple[bool, int, float]:
        """Return `(allowed, remaining, retry_after_seconds)`."""
        if limit <= 0:
            return True, 0, 0.0
        now = time.monotonic()
        cutoff = now - window_seconds
        key = (scope, principal)
        with self._lock:
            self._ops += 1
            if self._ops >= self._prune_interval:
                self._ops = 0
                self._prune_expired_locked(now)

            entry = self._buckets.get(key)
            if entry is None:
                if len(self._buckets) >= self._max_buckets:
                    self._prune_expired_locked(now)
                while len(self._buckets) >= self._max_buckets:
                    self._buckets.popitem(last=False)
                dq: deque[float] = deque()
                self._buckets[key] = (window_seconds, dq)
            else:
                _, dq = entry
                self._buckets.move_to_end(key)

            while dq and dq[0] <= cutoff:
                dq.popleft()
            if len(dq) >= limit:
                retry_after = max(0.1, (dq[0] + window_seconds) - now)
                return False, 0, retry_after
            dq.append(now)
            remaining = max(0, limit - len(dq))
            return True, remaining, 0.0


class AccessController:
    """Resolves caller identity, enforces optional API keys, and tracks rate limits."""

    def __init__(
        self,
        auth: AuthConfig,
        limits: LimitsConfig,
        rate_limit: RateLimitConfig,
        *,
        trust_cloudflare_headers: bool = True,
    ) -> None:
        self.auth = auth
        self.limits = limits
        self.rate_limit = rate_limit
        self.trust_cloudflare_headers = trust_cloudflare_headers
        self._keys: list[ApiKeyEntry] = list(auth.api_keys)
        self.limiter = SlidingWindowLimiter()

    def extract_client_ip(self, request: Request) -> str:
        peer = request.client.host if request.client is not None else "unknown"
        if self.trust_cloudflare_headers and peer in _LOOPBACK_HOSTS:
            cf_ip = request.headers.get("cf-connecting-ip")
            if cf_ip and cf_ip.strip():
                candidate = cf_ip.strip()
                try:
                    return str(ipaddress.ip_address(candidate))
                except ValueError:
                    return peer
        return peer

    def _match_bearer(self, token: str) -> ApiKeyEntry | None:
        candidate = hashlib.sha256(token.encode("utf-8")).hexdigest()
        matched: ApiKeyEntry | None = None
        for entry in self._keys:
            if hmac.compare_digest(candidate, entry.sha256):
                matched = entry
        return matched

    def authenticate(self, request: Request, *, require_admin: bool = False) -> CallerContext:
        client_ip = self.extract_client_ip(request)
        auth_header = request.headers.get("authorization")
        key_entry: ApiKeyEntry | None = None

        if auth_header:
            parts = auth_header.strip().split(None, 1)
            if len(parts) != 2 or parts[0].lower() != "bearer":
                raise HTTPException(
                    status_code=401,
                    detail="Invalid Authorization header; expected 'Bearer <token>'",
                )
            key_entry = self._match_bearer(parts[1].strip())
            if key_entry is None:
                raise HTTPException(status_code=401, detail="Invalid API key")

        if require_admin:
            if key_entry is None:
                raise HTTPException(status_code=401, detail="Admin API key required")
            if key_entry.tier != "admin":
                raise HTTPException(status_code=403, detail="Admin privileges required")

        if key_entry is None:
            if self.auth.require_api_key:
                raise HTTPException(status_code=401, detail="API key required")
            return CallerContext(
                tier="anonymous",
                principal=f"ip:{client_ip}",
                key_id=None,
                client_ip=client_ip,
                max_loci=self.limits.max_loci,
                max_total_bp=self.limits.max_total_bp,
                max_profile_loci=self.limits.max_profile_loci,
                max_profile_total_bp=self.limits.max_profile_total_bp,
                rpm_limit=self.rate_limit.anonymous_rpm,
                batch_per_hour_limit=self.rate_limit.anonymous_batch_per_hour,
            )

        return CallerContext(
            tier=key_entry.tier,
            principal=f"key:{key_entry.id}",
            key_id=key_entry.id,
            client_ip=client_ip,
            max_loci=self.limits.collaborator_max_loci,
            max_total_bp=self.limits.collaborator_max_total_bp,
            max_profile_loci=self.limits.collaborator_max_profile_loci,
            max_profile_total_bp=self.limits.collaborator_max_profile_total_bp,
            rpm_limit=self.rate_limit.collaborator_rpm,
            batch_per_hour_limit=self.rate_limit.collaborator_batch_per_hour,
        )

    def enforce_rpm(self, caller: CallerContext) -> dict[str, str]:
        if caller.tier == "admin":
            return {}
        allowed, remaining, retry_after = self.limiter.check_and_record(
            "rpm", caller.principal, caller.rpm_limit, 60.0
        )
        headers = {
            "X-RateLimit-Limit": str(caller.rpm_limit),
            "X-RateLimit-Remaining": str(remaining),
        }
        if not allowed:
            wait = str(int(math.ceil(retry_after)))
            headers["Retry-After"] = wait
            raise HTTPException(
                status_code=429,
                detail=f"Rate limit exceeded ({caller.rpm_limit} requests/minute)",
                headers=headers,
            )
        return headers

    def enforce_batch_quota(self, caller: CallerContext) -> None:
        if caller.tier == "admin":
            return
        allowed, _, retry_after = self.limiter.check_and_record(
            "batch_hour", caller.principal, caller.batch_per_hour_limit, 3600.0
        )
        if not allowed:
            wait = str(int(math.ceil(retry_after)))
            raise HTTPException(
                status_code=429,
                detail=f"Batch job quota exceeded ({caller.batch_per_hour_limit} batch jobs/hour)",
                headers={"Retry-After": wait},
            )
