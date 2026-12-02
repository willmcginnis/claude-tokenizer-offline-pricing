#!/usr/bin/env python3
"""Harvest a frequency-ranked pretoken inventory from the local markdown collection.

The diagnostic in `price_documents.py` settled where the remaining error is: when every
pretoken of a line is already priced, the line comes out exact — 22 of 22 on never-measured
documents. Every miss traced to an unpriced pretoken. So coverage of *pretokens*, not of
strings, is the whole remaining problem.

That is a far cheaper problem than it looks, for two reasons. A pretoken costs exactly one
oracle call regardless of how many documents contain it, and pretokens are Zipf-distributed,
so a small frequency head covers most of any new document. The staged FineWeb inventory is
the wrong head for this — its tail is web noise (`' Tlrritilf'`) — while the domain here is
dense technical markdown, of which there is a large, free, perfectly matched corpus on this
machine.

The five documents held out for evaluation are excluded by path, so their vocabulary is not
harvested from themselves. Pretokens they happen to share with the rest of the collection are
legitimate: that is generalisation from a different corpus, which is the thing being tested.

    .venv/bin/python scripts/harvest_pretokens.py [--top N]
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING, Any

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from mdtokval.parent import ensure_on_path  # noqa: E402  # see: import-after-syspath
from mdtokval.window import merge_unmeasurable  # noqa: E402  # see: import-after-syspath

ensure_on_path()

from tokrecon.pretok import pretokenize  # noqa: E402  # see: deferred-parent-import

if TYPE_CHECKING:
    from collections.abc import Iterable

PARENT = Path.home() / "claude-chat/workspaces/sonnet5-tokenizer-reconstruction"
ROOTS = (
    Path.home() / "dev",
    Path.home() / "claude-chat",
    Path.home() / ".claude" / "skills",
)
# Held out for evaluation — their own text must not seed the inventory.
EXCLUDED = {
    PARENT / "docs/data-sources.md",
    PARENT / "docs/search-space-and-shortcuts.md",
    PARENT / "docs/stretch-goals.md",
    PARENT / "LAYOUT.md",
    PARENT / "CLAUDE.md",
}
RANKED = REPO / "research" / "pretoken-frequency.json"
MAX_PRETOKEN = 48


def markdown_files() -> list[Path]:
    """Every markdown file under the roots, minus the held-out documents and git internals."""
    seen: dict[Path, None] = {}
    for root in ROOTS:
        if not root.exists():
            continue
        for path in root.rglob("*.md"):
            if ".git" in path.parts or path in EXCLUDED:
                continue
            seen.setdefault(path.resolve(), None)
    return list(seen)


def harvest(paths: Iterable[Path]) -> Counter[str]:
    """Occurrence counts of the units the PRICER asks for, across every readable file.

    These must be the pricer's units, not ``pretokenize``'s raw output. The oracle rejects
    whitespace-only content, so `price_documents.chunks_of` folds each whitespace-only chunk
    into a neighbour via ``merge_unmeasurable``; dropping those chunks instead — as this
    function originally did — yields a different unit set.

    On `|    86 | Elapsed time |` the raw chunks are ``['|', '   ', ' ', '86', ' |', ...]``.
    Dropping whitespace measures ``'86'``; merging asks for ``'    86'``. The campaign
    therefore priced a string the pricer never requests and never priced the one it does,
    which is why the predictor was still declining on whitespace-padded numbers after the
    collection was supposedly covered. Those declines were ~48% of the whole residual.
    """
    counts: Counter[str] = Counter()
    for path in paths:
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        for line in text.splitlines():
            if not line.strip():
                continue
            for chunk in merge_unmeasurable([c for c in pretokenize(line) if c]):
                if chunk.strip() and len(chunk) <= MAX_PRETOKEN:
                    counts[chunk] += 1
    return counts


def load_cache_keys() -> set[str]:
    keys: set[str] = set()
    with (REPO / "results" / "oracle-cache.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            try:
                record: Any = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(record, dict):
                keys.add(record["s"])
    return keys


def report(counts: Counter[str], priced: set[str]) -> list[tuple[str, int]]:
    ranked = counts.most_common()
    total = sum(counts.values())
    print(f"\n=== PRETOKEN INVENTORY: {len(ranked):,} distinct, {total:,} occurrences ===")
    covered = sum(n for p, n in ranked if p in priced)
    print(f"  already priced : {sum(1 for p, _ in ranked if p in priced):,} distinct")
    print(f"  occurrence coverage of the collection by what is priced: {covered / total:.2%}")

    print(f"\n  {'top-N by frequency':>20}{'occurrence share':>20}{'unpriced in N':>16}")
    running = 0
    marks = (1_000, 5_000, 20_000, 50_000, 100_000, 250_000, len(ranked))
    nxt = iter(sorted(marks))
    target = next(nxt)
    for i, (_, n) in enumerate(ranked, 1):
        running += n
        if i == target:
            unpriced = sum(1 for p, _ in ranked[:i] if p not in priced)
            print(f"  {i:>20,}{running / total:>19.2%}{unpriced:>16,}")
            target = next(nxt, -1)
    return ranked


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--top", type=int, default=150_000, help="how many ranked pretokens to stage")
    args = parser.parse_args(argv)

    files = markdown_files()
    print(f"harvesting {len(files):,} markdown files ({len(EXCLUDED)} held-out excluded) ...", flush=True)
    counts = harvest(files)
    priced = load_cache_keys()
    ranked = report(counts, priced)

    staged = [p for p, _ in ranked[: args.top] if p not in priced]
    # `harvested` is the audit record: every eligible pretoken this sweep harvested
    # (nonblank, at most MAX_PRETOKEN characters), holdout documents excluded by path.
    # Membership in it is what justifies readmitting a legacy-blocked pretoken to a
    # training table — see `price_documents.training_table`.
    RANKED.write_text(
        json.dumps({"targets": staged, "harvested": [p for p, _ in ranked], "ranked_through": args.top}),
        encoding="utf-8",
    )
    print(f"\nstaged {len(staged):,} unpriced pretokens from the top {args.top:,} -> {RANKED.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
