"""Separate the two error sources inside a whole-file reconstruction.

``reconstructed_count`` does two independent things and adds the results:

1. collapses every whitespace run to a single space, and adds ``+1`` for each run that was
   not already a single space (the tab / newline / multi-space rule);
2. reconstructs the collapsed text from per-chunk counts and per-boundary-type constants.

A whole-file error is the sum of whatever each of those gets wrong, and the two have
completely different fixes. Splitting them needs one extra oracle call — the count of the
*normalized* text — after which:

    pairwise error   = reconstruct(normalized chunks) - real(normalized)
    whitespace error = (real(normalized) + collapsed runs) - real(original)

Those two always sum to the observed error — that is algebra, not evidence, so it is worth
nothing as a check. The assumption that can actually be wrong is that *our* count of
collapsed runs matches the number the parent added. :func:`check_extra_term` tests that
directly, against the parent's own behaviour: reconstructing the normalized text should
cost exactly the run count less than reconstructing the original. If our count were off,
the split would still add up while quietly moving blame from one cause to the other.

The normalization is written as plain string operations rather than a regex, per the
workspace's function-over-regex rule. ``tests/test_whitespace.py`` carries a property-based
check that it agrees with the parent's regex form on arbitrary input.
"""

from __future__ import annotations

from dataclasses import dataclass


def normalize(text: str) -> str:
    """Collapse every whitespace run to a single space and trim the ends.

    Equivalent to the parent's ``re.sub(r"\\s+", " ", text).strip()``: ``str.split()`` with
    no argument splits on runs of exactly the characters ``\\s`` matches.
    """
    return " ".join(text.split())


def whitespace_runs(text: str) -> list[str]:
    """Every maximal run of whitespace, in order."""
    runs: list[str] = []
    current: list[str] = []
    for char in text:
        if char.isspace():
            current.append(char)
        elif current:
            runs.append("".join(current))
            current = []
    if current:
        runs.append("".join(current))
    return runs


def collapsed_runs(text: str) -> int:
    """How many whitespace runs were not already a single space.

    This is the ``+1``-per-run term the parent adds back after normalizing.
    """
    return sum(1 for run in whitespace_runs(text) if run != " ")


@dataclass(frozen=True, slots=True)
class ErrorSplit:
    """A whole-file reconstruction error attributed to its two independent causes."""

    total: int
    pairwise: int
    whitespace: int
    collapsed_runs: int
    real_original: int
    real_normalized: int
    reconstructed_normalized: int


class SplitMismatchError(RuntimeError):
    """Our collapsed-run count is not the one the parent actually added."""


def check_extra_term(
    *,
    reconstructed_original: int,
    reconstructed_normalized: int,
    text: str,
) -> int:
    """Confirm our run count is the term the parent added back. Returns that count.

    Normalized text contains only single spaces, so reconstructing it adds nothing for
    whitespace. The difference between the two reconstructions is therefore exactly the
    term the parent added for the original — which must equal :func:`collapsed_runs`.
    """
    observed = reconstructed_original - reconstructed_normalized
    expected = collapsed_runs(text)
    if observed != expected:
        raise SplitMismatchError(
            f"parent added {observed} for collapsed whitespace runs, we counted {expected}; "
            "the run-counting rule here no longer matches the parent's"
        )
    return expected


def split_error(
    *,
    reconstructed_total: int,
    real_original: int,
    real_normalized: int,
    text: str,
) -> ErrorSplit:
    """Attribute a whole-file error to the boundary model and the whitespace rule.

    Call :func:`check_extra_term` first: this function trusts that ``collapsed_runs``
    matches what the parent added, and cannot detect it if that stops being true.
    """
    runs = collapsed_runs(text)
    reconstructed_normalized = reconstructed_total - runs
    pairwise = reconstructed_normalized - real_normalized
    whitespace = real_normalized + runs - real_original
    total = reconstructed_total - real_original
    return ErrorSplit(
        total=total,
        pairwise=pairwise,
        whitespace=whitespace,
        collapsed_runs=runs,
        real_original=real_original,
        real_normalized=real_normalized,
        reconstructed_normalized=reconstructed_normalized,
    )
