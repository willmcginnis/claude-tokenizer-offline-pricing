#!/usr/bin/env python3
"""Measure adjacent-pretoken pairs to grow the join pool where it actually matters.

The junction model is data-limited, not structure-limited. Four structural changes were tried
and all lost to the plain two-sided character window — a separate mid-pretoken model, wider
windows, support-gated backoff, and a one-sided per-chunk memo. What does move it is more
observations: the per-junction miss rate falls log-linearly at -0.175 per doubling of joins,
so 99.9% per junction (~98% whole-line) is about 6x the joins away.

The staged FineWeb boundary representatives that fed earlier growth are exhausted — a re-run
consumes all 1,181,991 for zero calls. This is the replacement, and it is a better source.

For a pair of pretokens ``a`` and ``b`` that occur ADJACENT in real text, a single
measurement of ``a+b`` yields one exact join observation when both halves are already
priced. The pretoken harvest priced most of them, but a pair is counted whenever its
concatenation is nonblank and at most 60 characters (``MAX_PAIR``), so one half can be
whitespace-only and unpriced. When both are priced:

    k(a, b) = f(a) + f(b) - f(a+b)

That is one call per join, against roughly two for a prefix/suffix pair, and — more
importantly — the pairs are drawn from the real adjacency distribution, so the observations
land on the boundary windows that documents actually contain rather than on synthetic ones.

Held-out documents are excluded by path, and any concatenation that is itself a blocked
answer is dropped before measuring.

    .venv/bin/python scripts/harvest_junctions.py [--top N]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from itertools import pairwise
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

from harvest_pretokens import markdown_files  # noqa: E402  # see: import-after-syspath

from mdtokval import corpus, creds, prewarm  # noqa: E402  # see: import-after-syspath
from mdtokval.parent import ensure_on_path  # noqa: E402  # see: import-after-syspath
from mdtokval.pool import (  # noqa: E402  # see: import-after-syspath
    OraclePool,
    OracleUnavailableError,
    post_count_tokens,
)
from mdtokval.store import CountCache  # noqa: E402  # see: import-after-syspath

ensure_on_path()

from tokrecon.pretok import pretokenize  # noqa: E402  # see: deferred-parent-import

BATCH = 25_000
MAX_PAIR = 60


def harvest_pairs() -> Counter[str]:
    """Concatenations of adjacent pretokens, counted over the local markdown collection."""
    pairs: Counter[str] = Counter()
    for path in markdown_files():
        try:
            text = corpus.read_corpus(path)
        except (OSError, UnicodeDecodeError):
            continue
        for line in text.splitlines():
            if not line.strip():
                continue
            chunks = [c for c in pretokenize(line) if c]
            for left, right in pairwise(chunks):
                joined = left + right
                if joined.strip() and len(joined) <= MAX_PAIR:
                    pairs[joined] += 1
    return pairs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--top", type=int, default=1_500_000, help="most frequent pairs to measure")
    args = parser.parse_args(argv)

    blocked = set(json.loads((REPO / "research" / "holdout-blocklist.json").read_text(encoding="utf-8")))
    print("harvesting adjacent pretoken pairs from the collection ...", flush=True)
    pairs = harvest_pairs()
    print(f"  {len(pairs):,} distinct adjacent pairs, {sum(pairs.values()):,} occurrences")

    pool = OraclePool(creds.load_slots(), http_count=post_count_tokens)
    cache = CountCache(REPO / "results" / "oracle-cache.jsonl", pool.count)
    ranked = [p for p, _ in pairs.most_common(args.top) if p not in blocked]
    targets = cache.missing(ranked)
    workers = prewarm.worker_count(len(pool.live_labels))
    start = cache.size
    print(
        f"  {len(targets):,} unmeasured (blocked answers dropped) | table {start:,} | {workers} workers\n",
        flush=True,
    )

    began = time.monotonic()
    for offset in range(0, len(targets), BATCH):
        want = cache.missing(targets[offset : offset + BATCH])
        if not want:
            continue
        try:
            prewarm.prime(cache, want, workers=workers)
        except OracleUnavailableError as exc:
            print(f"\navailability wall: {exc}", flush=True)
            break
        elapsed = time.monotonic() - began
        print(
            f"  {min(offset + BATCH, len(targets)):>9,}/{len(targets):,} | table {cache.size:,} "
            f"(+{cache.size - start:,}) | {pool.stats.calls:,} calls @ "
            f"{pool.stats.calls / max(elapsed, 1e-9):.0f}/s | 429s {pool.stats.retries_429:,}",
            flush=True,
        )
    print(f"\ndone: table {start:,} -> {cache.size:,}, {pool.stats.calls:,} calls", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
