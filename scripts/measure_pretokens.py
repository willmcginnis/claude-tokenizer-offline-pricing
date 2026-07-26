#!/usr/bin/env python3
"""Measure the staged pretoken inventory, cheapest-first.

One call prices a pretoken forever, and a pretoken recurs across every document that uses it,
so this is the highest-yield way to spend the oracle that the project has found. The staged
list is frequency-ranked, so a kill at any point still leaves the most valuable half done.

Resumable and durable: every value is appended to the oracle cache as it arrives.

    .venv/bin/python scripts/measure_pretokens.py [--limit N]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from mdtokval import creds, prewarm  # noqa: E402  # see: import-after-syspath
from mdtokval.pool import (  # noqa: E402  # see: import-after-syspath
    OraclePool,
    OracleUnavailableError,
    post_count_tokens,
)
from mdtokval.store import CountCache  # noqa: E402  # see: import-after-syspath

STAGED = REPO / "research" / "pretoken-frequency.json"
BATCH = 10_000


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=0, help="stop after N pretokens (0 = all)")
    parser.add_argument("--per-slot", type=int, default=prewarm.REQUESTS_PER_SLOT)
    args = parser.parse_args(argv)

    targets = json.loads(STAGED.read_text(encoding="utf-8"))["targets"]
    if args.limit:
        targets = targets[: args.limit]
    pool = OraclePool(creds.load_slots(), http_count=post_count_tokens)
    cache = CountCache(REPO / "results" / "oracle-cache.jsonl", pool.count)
    workers = prewarm.worker_count(len(pool.live_labels), args.per_slot)
    start = cache.size
    print(
        f"{len(targets):,} staged | table {start:,} | {len(pool.live_labels)} slots | {workers} workers\n",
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
            f"  {min(offset + BATCH, len(targets)):>7,}/{len(targets):,} | table {cache.size:,} "
            f"(+{cache.size - start:,}) | {pool.stats.calls:,} calls @ {pool.stats.calls / max(elapsed, 1e-9):.0f}/s "
            f"| 429s {pool.stats.retries_429:,}",
            flush=True,
        )
    print(f"\ndone: table {start:,} -> {cache.size:,}, {pool.stats.calls:,} calls", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
