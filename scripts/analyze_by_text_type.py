#!/usr/bin/env python3
"""Break the zero-oracle result out by what kind of text is being priced.

A single headline number hides which text is hard. Markdown is not one thing — a prose
paragraph, a table row, a fenced code line and a URL have different pretoken shapes, different
vocabulary tails, and different junction counts, so they should be expected to price
differently and the aggregate should not be trusted to represent any of them.

Every line is classified into exactly one content type, and each type reports:

* its share of the evaluation corpus, so a good rate on a rare type is not mistaken for
  progress and a bad rate on a common one is not buried;
* whole-line exact rate, mean absolute error, and signed drift;
* the gap split into its two causes — a pretoken the table never priced (COVERAGE) versus
  every pretoken priced and the composition still wrong (JUNCTION). Those need different
  fixes, so an undifferentiated miss count is not actionable.

Classification is deliberately function-shaped — prefix and membership tests, no regular
expressions — so the rule for each type is readable and arguable.

    .venv/bin/python scripts/analyze_by_text_type.py
"""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import NamedTuple

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

from price_documents import chunks_of, load_cache, training_table  # noqa: E402  # see: import-after-syspath

PREDICTIONS = REPO / "research" / "broad-predictions.json"
LIST_MARKERS = ("- ", "* ", "+ ", "> ")
FENCE_MARKERS = ("```", "~~~")
URL_MARKERS = ("http://", "https://", "www.")
SYMBOL_DENSITY = 3


class Scored(NamedTuple):
    """One evaluated line: its prediction, its truth, and whether all pretokens were priced."""

    text: str
    guess: int
    truth: int
    covered: bool


def starts_ordered_list(text: str) -> bool:
    """`1. ` / `12) ` style — digits, then a period or paren, then a space."""
    digits = 0
    while digits < len(text) and text[digits].isdigit():
        digits += 1
    return digits > 0 and text[digits : digits + 2] in (". ", ") ")


def is_symbol_dense(text: str) -> bool:
    """Punctuation-heavy without sentence shape — code-ish prose."""
    symbols = sum(1 for c in text if not c.isalnum() and not c.isspace())
    return symbols * SYMBOL_DENSITY >= len(text)


# Ordered: the first matching rule wins, so precedence is explicit rather than nested.
RULES: tuple[tuple[str, object], ...] = (
    ("code fence", lambda t: t.startswith(FENCE_MARKERS)),
    ("table row", lambda t: t.startswith("|") and t.count("|") >= 2),
    ("heading", lambda t: t.startswith("#")),
    ("URL / link", lambda t: any(m in t for m in URL_MARKERS)),
    ("non-ASCII", lambda t: any(ord(c) > 127 for c in t)),
    ("inline code", lambda t: t.count("`") >= 2),
    ("list item", lambda t: t.startswith(LIST_MARKERS) or starts_ordered_list(t)),
    ("symbol-dense", is_symbol_dense),
    ("path-like", lambda t: t.count("/") >= 2 and " " not in t),
)


def classify(line: str) -> str:
    """Exactly one content type per line; `RULES` order encodes precedence."""
    text = line.strip()
    if not text:
        return "blank"
    for label, matches in RULES:
        if matches(text):  # type: ignore[operator]  # reason: RULES holds predicates over str
            return label
    return "prose"


def load_scored() -> dict[str, list[Scored]]:
    """Frozen predictions joined to measured truth, grouped by content type."""
    cache = load_cache()
    payload = json.loads(PREDICTIONS.read_text(encoding="utf-8"))
    rows: dict[str, list[Scored]] = defaultdict(list)
    for doc in payload.values():
        for text in doc["lines"]:
            guess = doc["hier"][text]
            if guess is None or text not in cache:
                continue
            rows[classify(text)].append(Scored(text, guess, cache[text], doc["covered"][text]))
    return rows


def estate_root(path: Path) -> str:
    """Which top-level tree under `$HOME` a document came from, for corpus composition."""
    try:
        relative = path.relative_to(Path.home())
    except ValueError:
        return str(path.parent)
    return relative.parts[0] if relative.parts else str(path)


def report_corpus() -> None:
    payload = json.loads(PREDICTIONS.read_text(encoding="utf-8"))
    print(f"\n=== EVALUATION CORPUS: {len(payload)} documents ===")
    roots: Counter[str] = Counter()
    for name in payload:
        roots[estate_root(Path(name))] += 1
    for root, count in roots.most_common(8):
        print(f"  {count:>3} from {root}")


def report_types(rows: dict[str, list[Scored]], total: int) -> None:
    print(f"\n=== BY CONTENT TYPE ({total:,} priced lines) ===")
    header = (
        f"  {'type':<14}{'lines':>7}{'share':>8}{'exact':>9}"
        f"{'MAE':>8}{'drift':>9}{'COVERAGE':>10}{'JUNCTION':>10}"
    )
    print(header)
    print("  " + "-" * (len(header) - 2))
    for kind in sorted(rows, key=lambda k: -len(rows[k])):
        items = rows[kind]
        n = len(items)
        exact = sum(1 for r in items if r.guess == r.truth)
        err = sum(abs(r.guess - r.truth) for r in items)
        drift = sum(r.guess - r.truth for r in items)
        truth = sum(r.truth for r in items)
        cov = sum(1 for r in items if r.guess != r.truth and not r.covered)
        jun = sum(1 for r in items if r.guess != r.truth and r.covered)
        print(
            f"  {kind:<14}{n:>7,}{n / total:>7.1%}{exact / n:>9.1%}"
            f"{err / n:>8.3f}{drift / max(truth, 1):>8.2%}{cov:>10}{jun:>10}"
        )


def report_gap(items: list[Scored], total: int) -> None:
    misses = [r for r in items if r.guess != r.truth]
    cov = [r for r in misses if not r.covered]
    jun = [r for r in misses if r.covered]
    print("\n=== GAP CHARACTERISATION ===")
    print(f"  misses {len(misses):,} of {total:,} ({len(misses) / total:.1%})")
    print(f"    COVERAGE (a pretoken was never priced): {len(cov):,} ({len(cov) / max(len(misses), 1):.0%})")
    print(
        f"    JUNCTION (all priced, composition wrong): {len(jun):,} ({len(jun) / max(len(misses), 1):.0%})"
    )

    print("\n  junction misses by line length (junctions compound multiplicatively):")
    seen: Counter[int] = Counter()
    missed: Counter[int] = Counter()
    for row in items:
        if not row.covered:
            continue
        bucket = min(len(chunks_of(row.text)) // 20 * 20, 80)
        seen[bucket] += 1
        missed[bucket] += row.guess != row.truth
    for bucket in sorted(seen):
        n = seen[bucket]
        print(
            f"    {bucket:>3}-{bucket + 19:<3} junctions  n={n:>5,}  missed {missed[bucket]:>4} ({missed[bucket] / n:>5.1%})"
        )


def report_unpriced(items: list[Scored]) -> None:
    table = training_table()
    unpriced: Counter[str] = Counter()
    for row in items:
        if row.covered:
            continue
        for chunk in chunks_of(row.text):
            if chunk not in table:
                unpriced[chunk] += 1
    print(f"\n  distinct unpriced pretokens across all lines: {len(unpriced):,}")
    print(f"    most frequent: {[p[:60] for p, _ in unpriced.most_common(6)]}")


def main() -> int:
    report_corpus()
    rows = load_scored()
    flat = [r for items in rows.values() for r in items]
    report_types(rows, len(flat))
    report_gap(flat, len(flat))
    report_unpriced(flat)
    return 0


if __name__ == "__main__":
    sys.exit(main())
