#!/usr/bin/env python3
"""Learn the systematic bias in pricing a pretoken the table has never seen.

When every pretoken of a line is already priced, the line comes out exact — that invariant
held at 28/28 on never-measured documents. Every remaining miss involves at least one
pretoken that had to be sub-segmented, and those misses are lopsided: 9 of 15 are exactly
+1. A lopsided error is not noise, it is bias, and bias is learnable.

The cause is structural. Sub-segmenting a novel pretoken invents joins that a real BPE
tokenizer would never make, because BPE merges greedily by rank inside a pretoken rather
than concatenating the longest pieces a table happens to hold. Each invented join tends to
cost slightly less than the model predicts, so the composed total tends to come in high.

To measure that without touching the evaluation documents, a sample of pretokens the table
DOES hold is treated as if novel: they are removed from the table, the join model is re-mined
from what is left, and each is priced by sub-segmentation. The gap between that price and the
known truth is the excess. It is then modelled per (piece-count, leading-space) bucket, since
error accumulates per invented join.

Training data is held-out *training* pretokens. The five evaluation documents are not read
here at all — `price_documents.py --score` is what tests whether the correction generalises.

    .venv/bin/python scripts/excess_model.py [--sample N]
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import TYPE_CHECKING

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

from price_documents import (  # noqa: E402  # see: import-after-syspath
    bucket,
    build_models,
    training_table,
)

from mdtokval import predict  # noqa: E402  # see: import-after-syspath

if TYPE_CHECKING:
    from collections.abc import Mapping

MODEL = REPO / "research" / "excess-model.json"
MIN_SUPPORT = 30


def learn(
    table: Mapping[str, int],
    sample: list[str],
    floor: int,
) -> tuple[dict[str, int], Counter[int]]:
    """Modal excess per bucket, measured on pretokens hidden from both table and join model."""
    hidden = dict(table)
    for text in sample:
        del hidden[text]
    k_of, _ = build_models(hidden)

    per_bucket: dict[str, list[int]] = defaultdict(list)
    overall: Counter[int] = Counter()
    for text in sample:
        pieces = predict.greedy_segment(text, hidden)
        if pieces is None or len(pieces) < 2:
            continue
        guess = predict.predict(text, hidden, k_of, floor=floor)
        if guess is None:
            continue
        excess = guess - table[text]
        per_bucket[bucket(len(pieces), text)].append(excess)
        overall[excess] += 1

    model: dict[str, int] = {}
    for key, values in per_bucket.items():
        if len(values) < MIN_SUPPORT:
            continue
        counts = Counter(values)
        best = max(counts.values())
        model[key] = min(v for v, n in counts.items() if n == best)
    return model, overall


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", type=int, default=40_000, help="pretokens to hide and price")
    args = parser.parse_args(argv)

    table = training_table()
    floor = min(table.values())
    estate = json.loads((REPO / "research" / "pretoken-frequency.json").read_text(encoding="utf-8"))
    pool = [p for p in estate["harvested"] if p in table and len(p) >= 3]
    rng = random.Random(11)  # noqa: S311  # nosec B311  # reason: reproducible sampling for a model fit, not cryptographic
    sample = rng.sample(pool, min(args.sample, len(pool)))
    print(
        f"\nhiding {len(sample):,} of {len(pool):,} priced harvested pretokens and re-mining joins ...",
        flush=True,
    )

    model, overall = learn(table, sample, floor)
    total = sum(overall.values())
    print(f"\n=== EXCESS OF SUB-SEGMENTATION ON {total:,} PSEUDO-NOVEL PRETOKENS ===")
    for value, count in sorted(overall.items()):
        print(f"  {value:+3d} : {count:>7,} ({count / total:6.2%}) {'#' * int(60 * count / total)}")
    exact = overall.get(0, 0)
    print(f"\n  uncorrected exact: {exact:,} ({exact / total:.2%})")
    print(f"  modal excess overall: {max(overall, key=lambda v: overall[v]):+d}")

    print(f"\n=== LEARNED CORRECTION ({len(model)} buckets with >= {MIN_SUPPORT} support) ===")
    print(f"  {'pieces|space':>14}{'excess':>9}")
    for key in sorted(model, key=lambda k: (int(k.split("|")[0]), k)):
        print(f"  {key:>14}{model[key]:>+9d}")

    MODEL.write_text(json.dumps({"buckets": model, "min_support": MIN_SUPPORT}), encoding="utf-8")
    print(f"\nwritten to {MODEL.name}  (validate with: price_documents.py then --score)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
