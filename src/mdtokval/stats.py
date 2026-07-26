"""Agreement statistics over per-line reconstruction results.

Pure: the confidence interval is computed by the parent project's ``wilson_interval``,
injected here rather than reimplemented, so the fidelity mathematics stays owned by the
parent project.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence


@dataclass(frozen=True, slots=True)
class LineOutcome:
    """One line's real-vs-reconstructed comparison."""

    number: int
    text: str
    real: int
    reconstructed: int

    @property
    def delta(self) -> int:
        """Reconstructed minus real. Zero is an exact hit; sign shows the direction."""
        return self.reconstructed - self.real

    @property
    def exact(self) -> bool:
        """Whether the reconstruction matched the oracle exactly."""
        return self.delta == 0


@dataclass(frozen=True, slots=True)
class Agreement:
    """Summary of a set of line outcomes."""

    total: int
    exact: int
    delta_histogram: tuple[tuple[int, int], ...]
    real_tokens: int
    reconstructed_tokens: int

    @property
    def rate(self) -> float:
        """Fraction of lines reconstructed exactly; ``0.0`` for an empty set."""
        return self.exact / self.total if self.total else 0.0

    @property
    def token_error(self) -> int:
        """Summed reconstructed tokens minus summed real tokens across all lines."""
        return self.reconstructed_tokens - self.real_tokens


def summarize(outcomes: Sequence[LineOutcome]) -> Agreement:
    """Aggregate per-line outcomes into an :class:`Agreement`."""
    histogram = Counter(outcome.delta for outcome in outcomes)
    return Agreement(
        total=len(outcomes),
        exact=sum(1 for outcome in outcomes if outcome.exact),
        delta_histogram=tuple(sorted(histogram.items())),
        real_tokens=sum(outcome.real for outcome in outcomes),
        reconstructed_tokens=sum(outcome.reconstructed for outcome in outcomes),
    )


def misses(outcomes: Sequence[LineOutcome]) -> list[LineOutcome]:
    """Every non-exact outcome, worst absolute error first, then by line number."""
    return sorted(
        (outcome for outcome in outcomes if not outcome.exact),
        key=lambda outcome: (-abs(outcome.delta), outcome.number),
    )


def confidence(
    agreement: Agreement,
    wilson_interval: Callable[[int, int], object],
) -> tuple[float, float] | None:
    """95% Wilson interval on the exact-agreement rate, via the parent's implementation."""
    if agreement.total == 0:
        return None
    interval = wilson_interval(agreement.exact, agreement.total)
    low = getattr(interval, "low", None)
    high = getattr(interval, "high", None)
    if not isinstance(low, float) or not isinstance(high, float):
        return None
    return (low, high)
