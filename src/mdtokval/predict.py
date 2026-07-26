"""A zero-oracle predictor of ``f(s)``.

The reconstruction this project validated is exact but not oracle-free: it prices a novel
chunk by measuring it. This module predicts that price instead, so a count can be produced
with no API call at all.

The method is the project's own composition turned into a predictor. For a novel string,
segment it into pieces already priced in a table, then compose:

    f(s)  ~=  sum f(piece_i)  -  sum k(piece_i, piece_{i+1})

Both halves are estimates. The pieces come from the measured table; each join cost ``k``
comes from a backoff model keyed on the boundary window, widest-first. That is the same
window key that prices *inter-chunk* junctions at 99.986% — it is weaker here, because these
are mid-string joins, but it is far better than nothing.

Segmentation prefers the LONGEST available piece at each position. Every join is an estimate,
so fewer joins means less accumulated error; longest-match minimises the join count. When k
is exact the composition is exact for *any* segmentation (that is the additivity property),
so the choice only matters to the degree k is wrong.

Measured on two held-out documents, training on a table frozen beforehand: 72.8% of all
needed strings exact, against a 22.8% lookup baseline. Everything here is pure — the table,
the k model and the segmentation are all injected.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import pairwise
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping, Sequence

# Widest first: a wider window is more specific and more accurate, but sparser.
DEFAULT_WIDTHS = (4, 3, 2, 1)

# No piece longer than this is considered. Beyond it the table is too sparse to help and the
# quadratic scan costs more than it returns.
DEFAULT_MAX_PIECE = 32


def window_key(left: str, right: str, width: int) -> tuple[str, str]:
    """Boundary window: the last ``width`` characters of ``left``, first ``width`` of ``right``."""
    return (left[-width:], right[:width])


def backoff_k(
    left: str,
    right: str,
    models: Mapping[int, Mapping[tuple[str, str], int]],
    fallback: int,
    widths: Sequence[int] = DEFAULT_WIDTHS,
) -> int:
    """Predicted join cost, trying each width in order and falling back to a constant.

    Widths are tried widest-first because a wider window is a more specific match. ``fallback``
    is used when no width has seen this boundary at all.
    """
    for width in widths:
        table = models.get(width)
        if table is not None:
            value = table.get(window_key(left, right, width))
            if value is not None:
                return value
    return fallback


def greedy_segment(
    text: str,
    table: Mapping[str, int],
    max_piece: int = DEFAULT_MAX_PIECE,
) -> list[str] | None:
    """Split ``text`` into the longest available table pieces, or ``None`` if impossible.

    Returns ``None`` when some position admits no piece at all — normally a character the
    table has never seen. Declining is deliberate: a guessed price for an unseen character
    would be indistinguishable from a real prediction in the results.
    """
    pieces: list[str] = []
    position = 0
    while position < len(text):
        limit = min(len(text), position + max_piece)
        for end in range(limit, position, -1):
            if text[position:end] in table:
                pieces.append(text[position:end])
                position = end
                break
        else:
            return None
    return pieces


def predict(
    text: str,
    table: Mapping[str, int],
    k_of: Callable[[str, str], int],
    max_piece: int = DEFAULT_MAX_PIECE,
    floor: int | None = None,
) -> int | None:
    """Predicted ``f(text)`` with no oracle call, or ``None`` if it cannot be segmented.

    ``floor`` clamps the result up to the oracle's known minimum. That is not papering over
    a bad estimate: `f` provably cannot return less, so any lower value is certainly wrong
    and the floor is strictly closer. It was added because the impossibility check caught
    two sub-floor predictions caused by an over-large ``k`` from a thinly-supported window
    (`" fini"` + `"te"` predicted k=10 against a true 7). Clamping removed both at no cost
    to exact-match accuracy.
    """
    pieces = greedy_segment(text, table, max_piece)
    if pieces is None:
        return None
    total = sum(table[piece] for piece in pieces)
    for left, right in pairwise(pieces):
        total -= k_of(left, right)
    return total if floor is None else max(total, floor)


def mine_joins(
    table: Mapping[str, int],
    max_length: int = 40,
) -> list[tuple[str, str, int]]:
    """Every ``(left, right, k)`` derivable from the table by splitting a known string.

    A string whose two halves are both priced yields an observed join cost
    ``k = f(left) + f(right) - f(left+right)``. This is free — it needs no new measurement,
    only strings the table already holds.
    """
    out: list[tuple[str, str, int]] = []
    for text, whole in table.items():
        if not 2 <= len(text) <= max_length:
            continue
        for i in range(1, len(text)):
            left, right = text[:i], text[i:]
            lv, rv = table.get(left), table.get(right)
            if lv is not None and rv is not None:
                out.append((left, right, lv + rv - whole))
    return out


@dataclass(frozen=True, slots=True)
class Evaluation:
    """Scored predictions over a held-out set."""

    predicted: int
    exact: int
    declined: int
    absolute_error: int
    known: int
    needed: int

    @property
    def novel_rate(self) -> float:
        """Exact rate over strings the predictor actually attempted."""
        return self.exact / self.predicted if self.predicted else 0.0

    @property
    def baseline(self) -> float:
        """What a pure lookup table achieves: the share already priced."""
        return self.known / self.needed if self.needed else 0.0

    @property
    def overall(self) -> float:
        """Share of everything needed that ends up exactly priced."""
        return (self.known + self.exact) / self.needed if self.needed else 0.0

    @property
    def mean_absolute_error(self) -> float:
        """Mean |predicted - true| over attempted strings."""
        return self.absolute_error / self.predicted if self.predicted else 0.0


def evaluate(
    truth: Mapping[str, int],
    predictor: Callable[[str], int | None],
    needed: int,
) -> Evaluation:
    """Score ``predictor`` against measured values.

    ``needed`` is the total number of strings the document required, including those already
    in the table; it is what makes the baseline and the result comparable.
    """
    predicted = exact = declined = error = 0
    for text, actual in truth.items():
        guess = predictor(text)
        if guess is None:
            declined += 1
            continue
        predicted += 1
        error += abs(guess - actual)
        exact += guess == actual
    return Evaluation(
        predicted=predicted,
        exact=exact,
        declined=declined,
        absolute_error=error,
        known=needed - len(truth),
        needed=needed,
    )


def impossible_predictions(
    predictions: Iterable[tuple[str, int]],
    floor: int,
) -> list[tuple[str, int]]:
    """Predictions below the oracle's observed floor — each one proves a bug.

    This is the analogue of the over-count test that falsified the earlier vocabulary result:
    a check the method cannot pass by luck. A ceiling test was tried too and rejected —
    ``f(s) <= floor + len(s)`` is violated by the ground truth itself, because the tokenizer
    is byte-level and a multi-byte character can cost more tokens than it has characters.
    """
    return [(text, value) for text, value in predictions if value < floor]
