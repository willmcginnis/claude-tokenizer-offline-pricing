"""Attribute a reconstruction error to the individual boundaries that caused it.

Reconstruction computes ``sum(chunk counts) - sum(K[type])``. If cross-chunk additivity
holds at all, then the oracle's own answer is ``sum(chunk counts) - sum(K_true)`` for the
true per-pair merge costs. Subtracting:

    reconstructed - real  ==  sum(K_true) - sum(K_assumed)

So every token of error decomposes exactly into per-boundary residuals, each measurable as
``raw(a) + raw(b) - raw(a+b)`` minus whatever constant the map supplied for that type.

That turns "the reconstruction is off by three on this line" into "these two camelCase
identifiers each cost two tokens less to merge than the L|L constant assumes." And when
the residuals sum to exactly the observed error, additivity itself is confirmed on this
domain and the boundary-type map is the *only* thing that needs fixing — a much stronger
claim than a correlation between misses and camelCase.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import TYPE_CHECKING

from .kmap import classify_pairs, measure_k

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from .parent import BoundaryTypeFn


@dataclass(frozen=True, slots=True)
class Residual:
    """One boundary where the assumed K differs from the measured one."""

    btype: str
    left: str
    right: str
    assumed: int
    actual: int

    @property
    def delta(self) -> int:
        """Tokens this boundary contributes to ``reconstructed - real``."""
        return self.actual - self.assumed


def residuals(
    chunks: Sequence[str],
    boundary_type: BoundaryTypeFn,
    kmap: Mapping[str, int],
    raw: Mapping[str, int],
) -> list[Residual]:
    """Per-boundary residuals for one chunk sequence, non-zero ones only."""
    out: list[Residual] = []
    for btype, left, right in classify_pairs(chunks, boundary_type):
        assumed = kmap[btype]
        actual = measure_k(left, right, raw)
        if actual != assumed:
            out.append(Residual(btype=btype, left=left, right=right, assumed=assumed, actual=actual))
    return out


def explained_delta(items: Sequence[Residual]) -> int:
    """Total error the residuals account for."""
    return sum(item.delta for item in items)


def delta_by_type(items: Sequence[Residual]) -> dict[str, int]:
    """How many tokens of error each boundary type is responsible for."""
    totals: Counter[str] = Counter()
    for item in items:
        totals[item.btype] += item.delta
    return dict(totals)


def count_by_type(items: Sequence[Residual]) -> dict[str, int]:
    """How many mis-priced boundaries each type contributed."""
    return dict(Counter(item.btype for item in items))


def pairs_needing_measurement(
    chunk_sequences: Sequence[Sequence[str]],
    boundary_type: BoundaryTypeFn,
) -> list[str]:
    """Every string a residual analysis will need measured: both sides and the merge."""
    needed: list[str] = []
    seen: set[str] = set()
    for chunks in chunk_sequences:
        for _, left, right in classify_pairs(chunks, boundary_type):
            for text in (left, right, left + right):
                if text not in seen:
                    seen.add(text)
                    needed.append(text)
    return needed
