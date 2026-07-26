"""The boundary-window composition — the method that actually achieved 3645/3645.

``scripts/reconstructed_counter.py`` is not the pipeline the parent project validated across
its fourteen datasets. That function keys the per-junction merge cost on a four-class
boundary *type* (``L|S``, ``P|D``, …) and pretokenizes with its own inline o200k regex. The
validated campaign — ``scripts/offline_reconstruct.py``, ``scripts/boundary_ktable.py`` —
uses ``tokrecon.pretok`` (the hand-coded cl100k-style scanner, which does *not* split
camelCase) and keys the merge cost on a two-character **boundary window**: the last two
characters of the left chunk and the first two of the right.

Same composition, finer key:

    count(text) = sum(count(chunk_i)) - sum(k(window(chunk_i, chunk_i+1)))

A window distinguishes ``(' 2', '02')`` from ``(' c', 'la')``, so the space-before-digit
case that the coarse type conflates is simply a different table entry. The table is learned
from a training corpus; a junction whose window was never seen is *novel* and the method
declines to predict rather than guessing — which is why coverage is reported alongside
accuracy.

Only the composition lives here. The pretokenizer is imported from the parent, never copied.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import pairwise
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence

WINDOW = 2


def window_key(left: str, right: str, width: int = WINDOW) -> tuple[str, str]:
    """The boundary window: last ``width`` chars of ``left``, first ``width`` of ``right``."""
    return (left[-width:], right[:width])


def junctions(chunks: Sequence[str]) -> list[tuple[str, str]]:
    """Adjacent chunk pairs."""
    return list(pairwise(chunks))


def raw_k(left: str, right: str, raw: Mapping[str, int]) -> int:
    """Merge cost of one junction, in raw-count space: ``raw(a) + raw(b) - raw(a+b)``.

    Raw space rather than the parent's overhead-cancelled content space: the per-message
    overhead cancels out of the composition either way, and staying raw means every value
    here is exactly what the oracle returned.
    """
    return raw[left] + raw[right] - raw[left + right]


def build_table(
    chunk_sequences: Iterable[Sequence[str]],
    raw: Mapping[str, int],
    width: int = WINDOW,
) -> dict[tuple[str, str], int]:
    """Learn window -> k from training sequences. First observation of a window wins."""
    table: dict[tuple[str, str], int] = {}
    for chunks in chunk_sequences:
        for left, right in junctions(chunks):
            key = window_key(left, right, width)
            if key not in table:
                table[key] = raw_k(left, right, raw)
    return table


def merge_unmeasurable(chunks: Sequence[str]) -> list[str]:
    """Fold whitespace-only chunks into the next chunk so every chunk can be measured.

    The oracle rejects a message whose content is only whitespace ("text content blocks must
    contain non-whitespace text"), and the cl100k scanner does emit standalone whitespace
    chunks — a markdown file's indented list items produce one per line. Since the count of
    such a chunk is unobtainable, it has to ride along with a neighbour.

    This is the parent's own convention, not an invention here: ``reconstructed_count``
    contains the same loop, for the same stated reason ("Merge any leftover standalone
    whitespace chunk into its neighbor so every chunk is measurable"). A trailing run with
    no successor attaches to the previous chunk instead.
    """
    merged: list[str] = []
    pending = ""
    for chunk in chunks:
        if not chunk.strip():
            pending += chunk
        else:
            merged.append(pending + chunk)
            pending = ""
    if pending and merged:
        merged[-1] += pending
    return merged


@dataclass(frozen=True, slots=True)
class Prediction:
    """A reconstruction attempt over one chunk sequence."""

    total: int | None
    novel_windows: int
    junctions: int

    @property
    def covered(self) -> bool:
        """Whether every junction's window was in the table."""
        return self.novel_windows == 0


def reconstruct(
    chunks: Sequence[str],
    chunk_counts: Mapping[str, int],
    table: Mapping[tuple[str, str], int],
    width: int = WINDOW,
) -> Prediction:
    """Compose a raw count from chunk counts and table lookups.

    Returns ``total=None`` when any junction's window is novel: the method declines rather
    than guessing, so a novel window shows up as reduced coverage, never as a wrong answer
    silently folded into the accuracy figure.
    """
    if not chunks:
        return Prediction(total=None, novel_windows=0, junctions=0)
    pairs = junctions(chunks)
    novel = sum(1 for left, right in pairs if window_key(left, right, width) not in table)
    if novel:
        return Prediction(total=None, novel_windows=novel, junctions=len(pairs))
    total = sum(chunk_counts[c] for c in chunks) - sum(
        table[window_key(left, right, width)] for left, right in pairs
    )
    return Prediction(total=total, novel_windows=0, junctions=len(pairs))


@dataclass(frozen=True, slots=True)
class JunctionAudit:
    """Per-junction verdict of a learned table against held-out truth.

    Per-line accuracy conflates two very different things: whether the window key is a
    valid model of the merge cost, and whether the table has seen enough text to cover a
    line end-to-end. One novel window in a forty-junction line hides thirty-nine correct
    predictions. This measures the model itself, junction by junction — the same metric the
    parent's own ``scripts/boundary_ktable.py`` reports.
    """

    correct: int
    wrong: int
    novel: int
    mispredictions: tuple[tuple[str, str, int, int], ...]

    @property
    def covered(self) -> int:
        """Junctions whose window the table had seen."""
        return self.correct + self.wrong

    @property
    def total(self) -> int:
        """All junctions examined."""
        return self.covered + self.novel

    @property
    def accuracy(self) -> float:
        """Share of covered junctions predicted exactly; ``0.0`` when none were covered."""
        return self.correct / self.covered if self.covered else 0.0

    @property
    def coverage(self) -> float:
        """Share of junctions whose window was known; ``0.0`` when there were none."""
        return self.covered / self.total if self.total else 0.0


def audit_junctions(
    chunk_sequences: Iterable[Sequence[str]],
    table: Mapping[tuple[str, str], int],
    raw: Mapping[str, int],
    width: int = WINDOW,
    keep: int = 40,
) -> JunctionAudit:
    """Check a learned table against the true k of every held-out junction."""
    correct = wrong = novel = 0
    misses: list[tuple[str, str, int, int]] = []
    for chunks in chunk_sequences:
        for left, right in junctions(chunks):
            predicted = table.get(window_key(left, right, width))
            if predicted is None:
                novel += 1
                continue
            actual = raw_k(left, right, raw)
            if predicted == actual:
                correct += 1
            else:
                wrong += 1
                if len(misses) < keep:
                    misses.append((left, right, predicted, actual))
    return JunctionAudit(correct=correct, wrong=wrong, novel=novel, mispredictions=tuple(misses))


def strings_for_table(chunk_sequences: Iterable[Sequence[str]]) -> list[str]:
    """Every string needed to learn a table: both sides of each junction and the merge."""
    needed: list[str] = []
    seen: set[str] = set()
    for chunks in chunk_sequences:
        for left, right in junctions(chunks):
            for text in (left, right, left + right):
                if text not in seen:
                    seen.add(text)
                    needed.append(text)
    return needed
