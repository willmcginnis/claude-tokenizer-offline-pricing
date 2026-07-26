"""Narrowing helpers for parsed JSON.

``json.load`` returns ``Any``. An ``isinstance(value, dict)`` check narrows it only to
``dict[Unknown, Unknown]``, which a strict type checker rightly refuses to let you index.
These two helpers do the narrowing once, in one place, with the cast that JSON's own data
model justifies: a JSON object always has string keys.

Both return ``None`` rather than raising, so callers decide whether a wrong-shaped value is
a hard error (a malformed credential blob) or a record to skip (a torn cache line).
"""

from __future__ import annotations

from typing import Any, cast


def as_object(value: Any) -> dict[str, Any] | None:
    """The value as a JSON object, or ``None`` if it is not one."""
    if isinstance(value, dict):
        return cast("dict[str, Any]", value)
    return None


def as_array(value: Any) -> list[Any] | None:
    """The value as a JSON array, or ``None`` if it is not one."""
    if isinstance(value, list):
        return cast("list[Any]", value)
    return None


def as_int(value: Any) -> int | None:
    """The value as an integer, or ``None``.

    ``bool`` is rejected: it is an ``int`` subclass in Python, but a JSON ``true`` standing
    in for a token count is corrupt data, not the number 1.
    """
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value
