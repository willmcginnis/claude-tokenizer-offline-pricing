"""Boundary-type K calibration.

The parent's reconstruction subtracts a per-boundary-type constant K at every chunk
junction: ``count(text) = sum(count(chunk)) - sum(K[type(a, b)])``. Its shipped ``KMAP``
covers the nine types its earlier corpora produced. Dense technical markdown produces more
— identifiers like ``o200k`` split letter/digit/letter, so ``L|D`` and ``D|L`` appear, and
neither is in the shipped map.

Why that matters for honest measurement: when ``reconstructed_count`` meets a type absent
from the map, it *measures* K on the spot as ``raw(a) + raw(b) - raw(a+b)`` from a pair in
the very line being reconstructed. If that type occurs once in the line, the measured K is
exactly the residual for that junction, so the junction is reconstructed perfectly by
construction. Agreement measured that way is inflated — the reconstruction was handed part
of the answer.

So calibration is a separate, earlier step: discover the types, measure K for each from
pairs drawn from a held-out slice, check the within-type variance, and freeze a map that
covers everything. Evaluation then runs against the frozen map and never measures anything
from the line under test.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from itertools import pairwise
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence

    from .parent import BoundaryTypeFn

# The parent's `char_class` maps every character to one of these four.
CHAR_CLASSES = ("L", "D", "S", "P")


def all_boundary_types() -> list[str]:
    """Every boundary type the parent's classifier can possibly emit (4x4 = 16)."""
    return [f"{left}|{right}" for left in CHAR_CLASSES for right in CHAR_CLASSES]


def saturated_kmap(value: int = 7) -> dict[str, int]:
    """A map covering all 16 types, for the spy pass.

    The values are irrelevant there: the spy only needs ``reconstructed_count`` to take its
    map-lookup branch rather than its measure-a-new-type branch, so that the strings it
    requests are exactly the chunks.
    """
    return dict.fromkeys(all_boundary_types(), value)


def classify_pairs(chunks: Sequence[str], boundary_type: BoundaryTypeFn) -> list[tuple[str, str, str]]:
    """``(type, left, right)`` for each adjacent chunk pair."""
    return [(boundary_type(left=a, right=b), a, b) for a, b in pairwise(chunks)]


def type_histogram(
    chunk_sequences: Iterable[Sequence[str]],
    boundary_type: BoundaryTypeFn,
) -> Counter[str]:
    """How often each boundary type occurs across many chunk sequences."""
    counts: Counter[str] = Counter()
    for chunks in chunk_sequences:
        for btype, _, _ in classify_pairs(chunks, boundary_type):
            counts[btype] += 1
    return counts


def sample_pairs_by_type(
    chunk_sequences: Iterable[Sequence[str]],
    boundary_type: BoundaryTypeFn,
    per_type: int,
) -> dict[str, list[tuple[str, str]]]:
    """Up to ``per_type`` distinct ``(left, right)`` pairs for each observed type.

    Distinct pairs, not distinct occurrences: measuring the same pair twice tells us nothing
    about whether K is constant within a type.
    """
    out: dict[str, list[tuple[str, str]]] = {}
    seen: dict[str, set[tuple[str, str]]] = {}
    for chunks in chunk_sequences:
        for btype, left, right in classify_pairs(chunks, boundary_type):
            bucket = out.setdefault(btype, [])
            been = seen.setdefault(btype, set())
            if len(bucket) >= per_type or (left, right) in been:
                continue
            been.add((left, right))
            bucket.append((left, right))
    return out


@dataclass(frozen=True, slots=True)
class KSummary:
    """Measured K values for one boundary type."""

    btype: str
    values: tuple[int, ...]

    @property
    def distinct(self) -> tuple[int, ...]:
        """The distinct K values seen, ascending."""
        return tuple(sorted(set(self.values)))

    @property
    def is_constant(self) -> bool:
        """True when every sampled pair of this type produced the same K."""
        return len(self.distinct) == 1

    @property
    def modal(self) -> int:
        """The most common K, ties broken toward the smaller value."""
        counts = Counter(self.values)
        best = max(counts.values())
        return min(k for k, n in counts.items() if n == best)


def measure_k(left: str, right: str, raw: Mapping[str, int]) -> int:
    """K for one pair, from already-measured raw counts: ``raw(a) + raw(b) - raw(a+b)``."""
    return raw[left] + raw[right] - raw[left + right]


def summarize_k(
    pairs_by_type: Mapping[str, Sequence[tuple[str, str]]],
    raw: Mapping[str, int],
) -> dict[str, KSummary]:
    """Measured-K summary per boundary type."""
    return {
        btype: KSummary(btype=btype, values=tuple(measure_k(a, b, raw) for a, b in pairs))
        for btype, pairs in pairs_by_type.items()
        if pairs
    }


def freeze_kmap(
    base: Mapping[str, int],
    summaries: Mapping[str, KSummary],
) -> tuple[dict[str, int], list[str]]:
    """Extend the parent's shipped map with calibrated values for types it lacks.

    Returns the frozen map plus the list of types newly added. The parent's own values are
    left untouched: they were learned on other corpora, which keeps them independent of the
    file under test. Any disagreement between a shipped value and what this corpus measures
    is a finding, reported separately rather than silently overwritten.
    """
    frozen = dict(base)
    added: list[str] = []
    for btype, summary in sorted(summaries.items()):
        if btype not in frozen:
            frozen[btype] = summary.modal
            added.append(btype)
    return frozen, added


def disagreements(
    base: Mapping[str, int],
    summaries: Mapping[str, KSummary],
) -> list[tuple[str, int, tuple[int, ...]]]:
    """Types where this corpus's measured K differs from the parent's shipped constant."""
    out: list[tuple[str, int, tuple[int, ...]]] = []
    for btype, summary in sorted(summaries.items()):
        shipped = base.get(btype)
        if shipped is not None and summary.distinct != (shipped,):
            out.append((btype, shipped, summary.distinct))
    return out
