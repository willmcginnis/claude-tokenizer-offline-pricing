"""Credential slots (pure parsing + one keychain airlock).

A user may keep several Claude Code logins side by side as "slots": each is a
``CLAUDE_SECURESTORAGE_CONFIG_DIR`` pointing at its own config dir, and each has its own
macOS keychain item holding that login's OAuth token. Spreading the oracle load across
slots multiplies the available request rate, because the ``count_tokens`` rate limit is a
per-account bucket.

Tokens are short-lived (~30 min) and rotate underneath us, so the token is re-read from the
keychain on demand rather than captured once at start.

A token is a bearer secret: it is never logged, never printed, never written to a result
file, and never placed in an exception message.
"""

from __future__ import annotations

import getpass
import os
from pathlib import Path

import json
import subprocess  # nosec B404  # reason: the macOS keychain is reachable only through the `security` CLI
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from .jsonshape import as_array, as_object

if TYPE_CHECKING:
    from collections.abc import Sequence

DEFAULT_ACCOUNT_USER = os.environ.get("MDTOKVAL_ACCOUNT_USER", getpass.getuser())

# Where a local tracker records the slot -> keychain-service mapping. Machine-specific; the
# default path can be overridden with MDTOKVAL_TRACKER_CONFIG. The file must exist:
# `load_slots` opens it directly, with no fallback.
TRACKER_CONFIG = os.environ.get(
    "MDTOKVAL_TRACKER_CONFIG",
    str(Path.home() / ".config" / "mdtokval" / "accounts.json"),
)


@dataclass(frozen=True, slots=True)
class Slot:
    """One credential slot: a label plus the keychain service holding its token."""

    label: str
    service: str
    account: str = DEFAULT_ACCOUNT_USER


class CredentialError(RuntimeError):
    """A slot's credential could not be read or parsed."""


def parse_slots(config: Any) -> list[Slot]:
    """Extract enabled Claude Code slots from a parsed tracker ``accounts.json``.

    Slots without a ``keychain_service`` are skipped: there is nothing to read. Disabled
    slots are skipped too, since the tracker marks them as not-currently-usable.
    """
    root = as_object(config)
    if root is None:
        raise CredentialError("accounts config is not a JSON object")
    accounts = as_array(root.get("accounts"))
    if accounts is None:
        raise CredentialError("accounts config has no 'accounts' list")
    slots: list[Slot] = []
    seen: set[str] = set()
    for element in accounts:
        entry = as_object(element)
        if entry is None:
            continue
        service = entry.get("keychain_service")
        label = entry.get("label")
        if not isinstance(service, str) or not isinstance(label, str):
            continue
        if entry.get("enabled") is False or service in seen:
            continue
        seen.add(service)
        slots.append(Slot(label=label, service=service))
    if not slots:
        raise CredentialError("no enabled slots with a keychain_service in the accounts config")
    return slots


def parse_token(blob: str) -> str:
    """Pull the OAuth access token out of a keychain credential blob.

    The blob is the JSON Claude Code stores per login. Only the access token is taken; the
    refresh token and any other field are ignored so they cannot leak downstream.
    """
    try:
        parsed: Any = json.loads(blob)
    except json.JSONDecodeError as exc:
        raise CredentialError("credential blob is not valid JSON") from exc
    payload = as_object(parsed)
    if payload is None:
        raise CredentialError("credential blob is not a JSON object")
    oauth = as_object(payload.get("claudeAiOauth"))
    if oauth is None:
        raise CredentialError("credential blob has no claudeAiOauth object")
    token = oauth.get("accessToken")
    if not isinstance(token, str) or not token:
        raise CredentialError("credential blob has no accessToken")
    return token


def parse_expiry_epoch(blob: str) -> float | None:
    """Seconds-since-epoch at which the blob's token expires, or ``None`` if absent.

    Claude Code stores ``expiresAt`` in milliseconds.
    """
    payload = as_object(json.loads(blob))
    oauth = as_object(payload.get("claudeAiOauth")) if payload is not None else None
    expires = oauth.get("expiresAt") if oauth is not None else None
    if isinstance(expires, bool) or not isinstance(expires, (int, float)):
        return None
    return float(expires) / 1000.0


def read_keychain_blob(  # pragma: no cover  # reason: subprocess IO adapter
    slot: Slot,
) -> str:
    """Read a slot's raw credential blob from the macOS keychain.

    Exercised end-to-end by the integration-marked slot liveness check; the parsing it
    feeds (``parse_token``) is unit-tested directly.
    """
    # Fixed argv, no shell. The only values that vary are the keychain service name, read
    # from the local tracker config by ``parse_slots``, and the account name, taken from
    # MDTOKVAL_ACCOUNT_USER or the OS username — nothing external reaches it.
    argv = [  # `security` resolved via PATH is the documented macOS invocation
        "security",
        "find-generic-password",
        "-s",
        slot.service,
        "-a",
        slot.account,
        "-w",
    ]
    try:
        completed = subprocess.run(argv, capture_output=True, text=True, check=True)  # noqa: S603  # nosec B603  # reason: see the comment above this call
    except subprocess.CalledProcessError as exc:
        # Deliberately does not include stdout/stderr: on some failure paths the
        # keychain echoes the item's contents.
        raise CredentialError(f"keychain read failed for slot {slot.label!r}") from exc
    return completed.stdout


def load_slots(  # pragma: no cover  # reason: filesystem IO adapter
    path: str = TRACKER_CONFIG,
) -> list[Slot]:
    """Read + parse the tracker's accounts config from disk.

    All the logic lives in ``parse_slots``, which is unit-tested directly.
    """
    with open(path, encoding="utf-8") as handle:  # noqa: PTH123  # reason: a single plain read; Path adds ceremony without value here
        return parse_slots(json.load(handle))


def redact(slots: Sequence[Slot]) -> list[str]:
    """Human-safe slot description — labels and services only, never tokens."""
    return [f"{s.label}({s.service})" for s in slots]
