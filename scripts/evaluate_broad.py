#!/usr/bin/env python3
"""Validate zero-oracle pricing on a wide, randomly-drawn slice of the local markdown collection.

The five-document result rests on 147 lines. That is thin enough that a lucky draw could
carry it, so this repeats the experiment on documents sampled at random from the 8,087
markdown files the pretoken harvest walked. Those files contributed *pretokens* to the table;
the **lines** sampled from them are ones absent from that run's training table, which is exactly
the deployment case — the domain's vocabulary is covered, and a document from that domain now
has to be priced cold.

Same discipline as the narrow evaluation: predictions are frozen to disk before any truth is
fetched, and every line scored is added to the blocklist afterwards. That keeps it out of the
tables that later calls to `price_documents.training_table` build, unless that function readmits
it, which it does for any blocklist entry outside the five-document answers that is also a
harvested pretoken. (`vocab_rounds.audit` and `audit_quiet` make their own readmission, against
a different answer set.)

    .venv/bin/python scripts/evaluate_broad.py --files 40      # predict, freeze
    .venv/bin/python scripts/evaluate_broad.py --score         # measure truth, score
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

from harvest_pretokens import markdown_files  # noqa: E402  # see: import-after-syspath
from price_documents import (  # noqa: E402  # see: import-after-syspath
    build_models,
    chunks_of,
    price,
    training_table,
)

from mdtokval import corpus, predict  # noqa: E402  # see: import-after-syspath

if TYPE_CHECKING:
    from collections.abc import Mapping

PREDICTIONS = REPO / "research" / "broad-predictions.json"
BLOCKLIST = REPO / "research" / "holdout-blocklist.json"
CORPUS = Path.home() / "dev" / "CLAUDE.md"
MAX_LINES_PER_FILE = 60


def sample_documents(count: int, seed: int) -> list[Path]:
    """Random markdown files, excluding the original corpus (its lines are training data)."""
    pool = sorted(p for p in markdown_files() if p != CORPUS.resolve())
    rng = random.Random(seed)  # noqa: S311  # nosec B311  # reason: reproducible document draw, not cryptographic
    return rng.sample(pool, min(count, len(pool)))


def collect(paths: list[Path], table: Mapping[str, int], seed: int) -> dict[str, list[str]]:
    """Unmeasured lines per document, capped so no single long file dominates the sample."""
    rng = random.Random(seed + 1)  # noqa: S311  # nosec B311  # reason: reproducible line draw, not cryptographic
    out: dict[str, list[str]] = {}
    for path in paths:
        try:
            text = corpus.read_corpus(path)
        except (OSError, UnicodeDecodeError):
            continue
        lines = [ln.text for ln in corpus.countable(corpus.split_lines(text)) if ln.text not in table]
        if not lines:
            continue
        out[str(path)] = rng.sample(lines, min(MAX_LINES_PER_FILE, len(lines)))
    return out


def predict_all(files: int, seed: int) -> int:
    table = training_table()
    floor = min(table.values())
    docs = collect(sample_documents(files, seed), table, seed)
    total = sum(len(v) for v in docs.values())
    print(f"\n{len(docs):,} documents | {total:,} never-measured lines")
    print("mining joins ...", flush=True)
    k_of, njoins = build_models(table)
    print(f"  {njoins:,} join observations")

    payload = {
        name: {
            "lines": lines,
            "hier": {t: price(t, table, k_of, floor) for t in lines},
            "flat": {t: predict.predict(t, table, k_of, floor=floor) for t in lines},
            "covered": {t: all(c in table for c in chunks_of(t)) for t in lines},
        }
        for name, lines in docs.items()
    }
    PREDICTIONS.write_text(json.dumps(payload), encoding="utf-8")
    print(f"predictions frozen to {PREDICTIONS.name} (no truth fetched yet)")
    return 0


def score() -> int:
    from mdtokval import creds, prewarm  # noqa: PLC0415  # see: deferred-oracle-import
    from mdtokval.pool import OraclePool, post_count_tokens  # noqa: PLC0415  # see: deferred-oracle-import
    from mdtokval.store import CountCache  # noqa: PLC0415  # see: deferred-oracle-import

    payload = json.loads(PREDICTIONS.read_text(encoding="utf-8"))
    wanted = sorted({t for doc in payload.values() for t in doc["lines"]})
    pool = OraclePool(creds.load_slots(), http_count=post_count_tokens)
    cache = CountCache(REPO / "results" / "oracle-cache.jsonl", pool.count)
    missing = cache.missing(wanted)
    print(f"truth for {len(wanted):,} lines ({len(missing):,} unmeasured) ...", flush=True)
    if missing:
        prewarm.prime(cache, missing, workers=prewarm.worker_count(len(pool.live_labels)))

    hier = flat = n = 0
    cov_hit = cov_n = unc_hit = unc_n = 0
    errors: Counter[int] = Counter()
    pred_sum = true_sum = 0
    for doc in payload.values():
        for text in doc["lines"]:
            truth = cache.raw(text)
            guess, plain = doc["hier"][text], doc["flat"][text]
            n += 1
            if plain is not None and plain == truth:
                flat += 1
            if guess is None:
                continue
            # Truth accumulates only for lines that were actually priced. Summing it for
            # declined lines too would charge the drift figure for tokens the predictor never
            # claimed, which reads as a large systematic under-count that is not there.
            true_sum += truth
            pred_sum += guess
            errors[guess - truth] += 1
            ok = guess == truth
            hier += ok
            if doc["covered"][text]:
                cov_n += 1
                cov_hit += ok
            else:
                unc_n += 1
                unc_hit += ok

    print(f"\n=== BROAD EVALUATION: {n:,} never-measured lines, {len(payload)} documents ===")
    print(f"  flat predictor      : {flat:,}  ({flat / n:.1%})")
    print(f"  pretoken composition: {hier:,}  ({hier / n:.1%})")
    print(
        f"\n  all pretokens priced: {cov_hit:,}/{cov_n:,}  ({cov_hit / max(cov_n, 1):.2%})   <- the invariant"
    )
    print(f"  some pretoken novel : {unc_hit:,}/{unc_n:,}  ({unc_hit / max(unc_n, 1):.1%})")
    drift = (pred_sum - true_sum) / true_sum
    print(f"\n  corpus-total drift  : {pred_sum:,} vs true {true_sum:,}  ({drift:+.4%})")
    mae = sum(abs(e) * c for e, c in errors.items()) / max(sum(errors.values()), 1)
    print(f"  mean absolute error : {mae:.3f} tokens/line")
    print(f"  error distribution  : {dict(sorted(errors.items())[:9])}")
    print(f"  calls spent scoring : {pool.stats.calls:,}")

    blocked = set(json.loads(BLOCKLIST.read_text(encoding="utf-8")))
    before = len(blocked)
    blocked |= set(wanted)
    BLOCKLIST.write_text(json.dumps(sorted(blocked)), encoding="utf-8")
    print(f"\n  blocklist {before:,} -> {len(blocked):,} (these lines are answers now)")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--files", type=int, default=40, help="documents to draw")
    parser.add_argument("--seed", type=int, default=7, help="draw seed")
    parser.add_argument("--score", action="store_true", help="measure truth and score")
    args = parser.parse_args(argv)
    return score() if args.score else predict_all(args.files, args.seed)


if __name__ == "__main__":
    sys.exit(main())
