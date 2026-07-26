"""The corpus under test: line splitting and reproducible sampling.

The target is ``~/dev/CLAUDE.md`` — dense technical markdown: tables, backticked
identifiers, absolute paths, code fences, bold-attached punctuation. That mix is exactly
what the parent project's fourteen validated datasets (six code languages, English prose,
German/French/Spanish, CJK) do not contain.

Blank and whitespace-only lines are excluded from sampling. ``count_tokens`` rejects a
message with empty content, and the parent's reconstruction falls back to a whole-text
oracle call when its pretokenizer yields no chunks, so such a line would measure nothing
about the reconstruction.
"""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path


@dataclass(frozen=True, slots=True)
class Line:
    """One line of the corpus, with its 1-based line number."""

    number: int
    text: str


def split_lines(text: str) -> list[Line]:
    """Split into 1-based numbered lines, without their trailing newline."""
    return [Line(number=i, text=t) for i, t in enumerate(text.split("\n"), start=1)]


def countable(lines: Sequence[Line]) -> list[Line]:
    """Lines with at least one non-whitespace character."""
    return [line for line in lines if line.text.strip()]


def sample(lines: Sequence[Line], size: int, seed: int) -> list[Line]:
    """A seeded random sample, returned in file order so the log reads top-to-bottom.

    Seeded so the exact sample is reproducible from the run log alone. If ``size`` meets or
    exceeds the population, every line is returned.
    """
    if size >= len(lines):
        return list(lines)
    rng = random.Random(seed)  # noqa: S311  # nosec B311  # reason: reproducible corpus sampling; a CSPRNG would defeat the point, which is that the sample is replayable from the seed alone
    picked = rng.sample(range(len(lines)), size)
    return [lines[i] for i in sorted(picked)]


def read_corpus(path: Path) -> str:  # pragma: no cover  # reason: filesystem IO adapter
    """Read the corpus file as text.

    The logic downstream of it — ``split_lines``, ``countable``, ``sample`` — is pure and
    unit-tested directly.
    """
    return path.read_text(encoding="utf-8")


def fingerprint(text: str) -> dict[str, object]:
    """Identify the exact revision measured.

    ``~/dev/CLAUDE.md`` is a living document — it was edited partway through this project's
    own scaffolding — so a token count is only meaningful next to a hash of the bytes it
    was taken from.
    """
    encoded = text.encode("utf-8")
    return {
        "sha256": hashlib.sha256(encoded).hexdigest(),
        "bytes": len(encoded),
        "chars": len(text),
        "lines": len(text.split("\n")),
    }


def held_out(lines: Sequence[Line], exclude: Sequence[Line]) -> list[Line]:
    """Lines not present in ``exclude``, by line number.

    Used to keep boundary-type calibration off the lines it will later be evaluated on.
    """
    blocked = {line.number for line in exclude}
    return [line for line in lines if line.number not in blocked]
