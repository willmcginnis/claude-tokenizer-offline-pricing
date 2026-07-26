"""Multi-slot ``count_tokens`` client.

``count_tokens`` is free — it runs no inference and bills no tokens — but it does consume
request rate limit, and that limit is a per-account bucket. Rotating across Will's several
credential slots therefore multiplies throughput roughly by the number of slots.

The rotation logic here is pure and injected-IO: the keychain read, the HTTPS call, and the
sleep are all parameters, so the whole retry/rotate/refresh state machine is unit-testable
without touching the network or the keychain.

Failure policy, deliberately unclever (per Will: the 429s seen in the parent project were
intermittent, so do not over-engineer around them):

* ``401``/``403`` — this slot's short-lived token rotated underneath us. Re-read it from the
  keychain once and retry the same slot; if it fails again, retire the slot for this run.
* ``429`` — this slot's bucket is momentarily empty. Hop to the next slot immediately. Only
  once every live slot has said 429 in a row do we sleep, briefly.
* ``5xx`` / network errors — transient. Retry with a short backoff, bounded.
* ``4xx`` otherwise (notably ``400`` for empty message content) — a real, deterministic
  error in the request. Raise immediately; retrying cannot help.
"""

from __future__ import annotations

import http.client
import json
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from .creds import CredentialError, parse_token, read_keychain_blob

if TYPE_CHECKING:
    from collections.abc import Sequence

    from .creds import Slot

COUNT_TOKENS_URL = "https://api.anthropic.com/v1/messages/count_tokens"
ANTHROPIC_VERSION = "2023-06-01"
DEFAULT_MODEL = "claude-sonnet-5"

# Injected IO shapes.
BlobReader = Callable[["Slot"], str]
HttpCounter = Callable[[str, str], int]  # (token, text) -> input_tokens
Sleeper = Callable[[float], None]


class OracleHttpError(RuntimeError):
    """A ``count_tokens`` call returned an HTTP error status."""

    def __init__(self, status: int, detail: str = "") -> None:
        super().__init__(f"count_tokens HTTP {status}{f': {detail}' if detail else ''}")
        self.status = status


class OracleUnavailableError(RuntimeError):
    """Every credential slot is exhausted or retired; no call can be made."""


@dataclass(frozen=True, slots=True)
class RetryPolicy:
    """How long to wait and how hard to try before giving up on a call."""

    rate_limit_pause: float = 0.5
    network_pause: float = 1.0
    max_network_retries: int = 8
    max_rounds: int = 40


@dataclass
class PoolStats:
    """Counters describing what a run actually cost. Written into the run log."""

    calls: int = 0
    retries_429: int = 0
    retries_auth: int = 0
    retries_network: int = 0
    retired_slots: list[str] = field(default_factory=list[str])
    per_slot: dict[str, int] = field(default_factory=dict[str, int])


def post_count_tokens(  # pragma: no cover  # reason: network IO adapter — the retry/rotate logic that consumes it is unit-tested with an injected stand-in
    token: str,
    text: str,
    *,
    url: str = COUNT_TOKENS_URL,
    model: str = DEFAULT_MODEL,
    timeout: float = 30.0,
) -> int:
    """POST one ``count_tokens`` request and return ``input_tokens``."""
    body = json.dumps({"model": model, "messages": [{"role": "user", "content": text}]}).encode()
    request = urllib.request.Request(  # noqa: S310  # reason: url defaults to the COUNT_TOKENS_URL https:// constant and is never built from external input
        url,
        data=body,
        method="POST",
        headers={
            "Authorization": f"Bearer {token}",
            "anthropic-version": ANTHROPIC_VERSION,
            "content-type": "application/json",
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310  # nosec B310  # reason: the URL defaults to the COUNT_TOKENS_URL https:// constant and is never built from external input, so no file:/ or custom scheme can reach here
            return int(json.load(response)["input_tokens"])
    except urllib.error.HTTPError as exc:
        detail = ""
        if exc.code not in (401, 403, 429):
            # Body of a 400 explains what was wrong with the request; it contains no
            # credential material. Auth/rate errors are self-explanatory and skipped.
            detail = exc.read()[:200].decode("utf-8", "replace")
        raise OracleHttpError(exc.code, detail) from exc
    except (urllib.error.URLError, http.client.HTTPException, OSError) as exc:
        raise OracleHttpError(0, type(exc).__name__) from exc


class OraclePool:
    """Round-robin ``count_tokens`` across credential slots, refreshing tokens on demand."""

    def __init__(
        self,
        slots: Sequence[Slot],
        *,
        read_blob: BlobReader = read_keychain_blob,
        http_count: HttpCounter = post_count_tokens,
        sleep: Sleeper = time.sleep,
        policy: RetryPolicy | None = None,
    ) -> None:
        if not slots:
            raise OracleUnavailableError("no credential slots supplied")
        self._slots = list(slots)
        self._read_blob = read_blob
        self._http_count = http_count
        self._sleep = sleep
        self._policy = policy or RetryPolicy()
        self._tokens: dict[str, str] = {}
        self._live: list[Slot] = list(slots)
        self._cursor = 0
        self._lock = threading.Lock()
        self.stats = PoolStats()

    @property
    def live_labels(self) -> list[str]:
        """Labels of slots not yet retired."""
        with self._lock:
            return [s.label for s in self._live]

    def _next_slot(self) -> Slot:
        with self._lock:
            if not self._live:
                raise OracleUnavailableError("all credential slots retired")
            slot = self._live[self._cursor % len(self._live)]
            self._cursor += 1
            return slot

    def _retire(self, slot: Slot) -> None:
        with self._lock:
            if slot in self._live:
                self._live.remove(slot)
                self.stats.retired_slots.append(slot.label)

    def _token_for(self, slot: Slot, *, refresh: bool = False) -> str:
        with self._lock:
            cached = self._tokens.get(slot.label)
            if cached is not None and not refresh:
                return cached
        token = parse_token(self._read_blob(slot))
        with self._lock:
            self._tokens[slot.label] = token
        return token

    def _record_success(self, slot: Slot) -> None:
        with self._lock:
            self.stats.calls += 1
            self.stats.per_slot[slot.label] = self.stats.per_slot.get(slot.label, 0) + 1

    def _try_slot(self, slot: Slot, text: str) -> int | None:
        """One attempt against one slot. Returns the count, or ``None`` to rotate onward."""
        try:
            token = self._token_for(slot)
        except CredentialError:
            self._retire(slot)
            return None
        try:
            count = self._http_count(token, text)
        except OracleHttpError as exc:
            return self._handle_http_error(exc, slot, text)
        self._record_success(slot)
        return count

    def _handle_http_error(self, exc: OracleHttpError, slot: Slot, text: str) -> int | None:
        if exc.status in (401, 403):
            return self._retry_after_auth_failure(slot, text)
        if exc.status == 429:
            with self._lock:
                self.stats.retries_429 += 1
            return None
        if exc.status == 0 or exc.status >= 500:
            with self._lock:
                self.stats.retries_network += 1
            return None
        raise exc

    def _retry_after_auth_failure(self, slot: Slot, text: str) -> int | None:
        """A rotated token is the common case, so re-read the keychain and try once more."""
        with self._lock:
            self.stats.retries_auth += 1
        try:
            token = self._token_for(slot, refresh=True)
            count = self._http_count(token, text)
        except (CredentialError, OracleHttpError):
            self._retire(slot)
            return None
        self._record_success(slot)
        return count

    def count(self, text: str) -> int:
        """``count_tokens(text)`` via whichever slot answers first."""
        network_failures = 0
        for round_index in range(self._policy.max_rounds * len(self._slots)):
            slot = self._next_slot()
            before = self.stats.retries_network
            result = self._try_slot(slot, text)
            if result is not None:
                return result
            if self.stats.retries_network > before:
                network_failures += 1
                if network_failures > self._policy.max_network_retries:
                    raise OracleUnavailableError(f"network kept failing after {network_failures} tries")
                self._sleep(self._policy.network_pause)
            elif (round_index + 1) % max(len(self.live_labels), 1) == 0:
                # A full lap of rate-limited slots: everyone's bucket is empty right now.
                self._sleep(self._policy.rate_limit_pause)
        raise OracleUnavailableError("exhausted rotation without a successful count")
