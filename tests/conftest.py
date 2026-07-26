"""Shared test helpers."""

from __future__ import annotations


def char_class(ch: str) -> str:
    """Mirror of the parent's four-way character classifier."""
    if ch.isalpha():
        return "L"
    if ch.isdigit():
        return "D"
    if ch.isspace():
        return "S"
    return "P"


def boundary_type(left: str, right: str) -> str:
    """Local stand-in matching the parent's ``boundary_type`` contract.

    Kept here rather than imported from the parent project so the unit suite stays free of
    that import's keychain side effect. The real classifier is exercised by the
    integration-marked tests.
    """
    return f"{char_class(left[-1])}|{char_class(right[0])}"
