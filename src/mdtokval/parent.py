"""Import shim for the parent project's tokenizer code.

The reconstruction under test lives in
``~/claude-chat/workspaces/sonnet5-tokenizer-reconstruction`` and stays owned there. This
box deliberately imports it rather than copying it: a forked tokenizer would validate a
copy, not the thing that was validated 3645/3645 across fourteen datasets.

Two loaders, split by side effect:

* :func:`load_encode` / :func:`load_fidelity` import from the parent's ``src/tokrecon``
  package. Pure, no credentials touched.
* :func:`load_reconstructor` imports the parent's ``scripts/reconstructed_counter``, which
  reads the default slot's keychain token at module scope. That token is never used here —
  we always pass our own multi-slot oracle into ``reconstructed_count`` — but the read
  happens as a side effect of the import and needs a live default slot.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping
    from types import ModuleType

PARENT_ROOT = Path.home() / "claude-chat" / "workspaces" / "sonnet5-tokenizer-reconstruction"


class ReconstructFn(Protocol):
    """The parent's ``reconstructed_count_typed(text, oracle, kmap) -> int``.

    The SUPERSEDED coarse variant — o200k chunks keyed by a four-class boundary type.
    Phases A, B and the calibration/spy machinery target this one deliberately: it is what
    the brief pointed at, and its behaviour is what those phases measured.
    """

    def __call__(self, text: str, oracle: Any, kmap: Mapping[str, int]) -> int: ...


class ExactReconstructFn(Protocol):
    """The parent's ``reconstructed_count(text, oracle) -> int`` — the exact path."""

    def __call__(self, text: str, oracle: Any) -> int: ...


class BoundaryTypeFn(Protocol):
    """The parent's ``boundary_type(left, right) -> 'L|S'``-style classifier."""

    def __call__(self, left: str, right: str) -> str: ...


class ParentMissingError(RuntimeError):
    """The parent tokenizer project is not where we expect it."""


def ensure_on_path(root: Path = PARENT_ROOT) -> None:
    """Put the parent's ``src`` and ``scripts`` dirs on ``sys.path`` (idempotent)."""
    if not root.is_dir():
        raise ParentMissingError(f"parent tokenizer project not found at {root}")
    for sub in ("src", "scripts"):
        entry = str(root / sub)
        if entry not in sys.path:
            sys.path.insert(0, entry)


def load_encode(  # pragma: no cover  # reason: import-side-effect adapter
    root: Path = PARENT_ROOT,
) -> ModuleType:
    """The parent's ``tokrecon.encode`` module (``boundary_type``, ``reconstruct_count_typed``)."""
    ensure_on_path(root)
    import tokrecon.encode as module  # noqa: PLC0415  # see: deferred-parent-import

    return module


def load_fidelity(  # pragma: no cover  # reason: import-side-effect adapter
    root: Path = PARENT_ROOT,
) -> ModuleType:
    """The parent's ``tokrecon.fidelity`` module (``wilson_interval``)."""
    ensure_on_path(root)
    import tokrecon.fidelity as module  # noqa: PLC0415  # see: deferred-parent-import

    return module


def load_reconstructor(  # pragma: no cover  # reason: import-side-effect adapter
    root: Path = PARENT_ROOT,
) -> ModuleType:
    """The parent's ``reconstructed_counter`` script module.

    Importing it reads the default slot's OAuth token. That token is unused by this project
    (we inject our own pooled oracle), but the read must succeed for the import to complete.
    """
    ensure_on_path(root)
    import reconstructed_counter as module  # noqa: PLC0415  # see: deferred-parent-import

    return module


def load_cl100k_pretokenizer(  # pragma: no cover  # reason: import-side-effect adapter
    root: Path = PARENT_ROOT,
) -> Callable[[str], list[str]]:
    """The parent's validated ``tokrecon.pretok.pretokenize``.

    The hand-coded cl100k-style scanner used by the campaign that reached 3645/3645 — and,
    unlike the o200k regex inside ``reconstructed_counter``, it does not split camelCase.
    """
    ensure_on_path(root)
    from tokrecon.pretok import pretokenize  # noqa: PLC0415  # see: deferred-parent-import

    return pretokenize


def load_counter(
    root: Path = PARENT_ROOT,
) -> ModuleType:  # pragma: no cover  # reason: import-side-effect adapter
    """The parent's ``tokrecon.counter`` — the exact path plus its apostrophe trigger."""
    ensure_on_path(root)
    import tokrecon.counter as module  # noqa: PLC0415  # see: deferred-parent-import

    return module
