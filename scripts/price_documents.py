#!/usr/bin/env python3
"""Price never-measured documents with zero oracle calls, using pretoken structure.

The flat predictor segments a string into whatever table pieces fit. That ignores the one
piece of structure the tokenizer actually guarantees: BPE never merges across a *pretoken*
boundary, so those junctions are the ones the window model prices at ~99.96%. Segmenting
anywhere else invents joins whose cost has to be guessed.

So this prices hierarchically:

    line -> pretokens (structural, k is reliable)
              -> if a pretoken is unpriced, sub-segment it (k is a guess)

and composes with the project's exact identity ``f(text) = sum f(c) - sum k(c_i, c_i+1)``.

The documents priced here were never measured — no line of them is in the table, and the
predictions are written to disk BEFORE any truth is fetched, so the scoring step cannot be
contaminated by having seen the answer.

    .venv/bin/python scripts/price_documents.py            # predict, write predictions
    .venv/bin/python scripts/price_documents.py --score    # measure truth, score
"""

from __future__ import annotations

import argparse
import json
import sys
from itertools import pairwise
from pathlib import Path
from typing import TYPE_CHECKING, Any

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from mdtokval import corpus, predict, window  # noqa: E402  # see: import-after-syspath
from mdtokval.parent import ensure_on_path  # noqa: E402  # see: import-after-syspath

ensure_on_path()

from tokrecon.pretok import pretokenize  # noqa: E402  # see: deferred-parent-import

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

PARENT = Path.home() / "claude-chat/workspaces/sonnet5-tokenizer-reconstruction"
DOCUMENTS = (
    "docs/data-sources.md",
    "docs/search-space-and-shortcuts.md",
    "docs/stretch-goals.md",
    "LAYOUT.md",
    "CLAUDE.md",
)
PREDICTIONS = REPO / "research" / "fresh-document-predictions.json"
WIDTHS = (4, 3, 2, 1)


def load_cache() -> dict[str, int]:
    out: dict[str, int] = {}
    with (REPO / "results" / "oracle-cache.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            try:
                record: Any = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(record, dict):
                out[record["s"]] = record["n"]
    return out


def chunks_of(text: str) -> list[str]:
    """Pretokens of ``text``, with unmeasurable (whitespace-only) ones merged into a neighbour."""
    return window.merge_unmeasurable([c for c in pretokenize(text) if c])


def bucket(pieces: int, text: str) -> str:
    """Excess-model key. Error accumulates per invented join, so piece count is the axis."""
    return f"{min(pieces, 8)}|{'sp' if text[:1] == ' ' else 'ns'}"


def price(
    text: str,
    table: Mapping[str, int],
    k_of: Callable[[str, str], int],
    floor: int,
    excess: Mapping[str, int] | None = None,
) -> int | None:
    """Predicted ``f(text)`` composed over pretokens; ``None`` if any pretoken is unpriceable.

    A pretoken the table holds is priced exactly. One it does not hold has to be
    sub-segmented, which invents joins BPE would never make and biases the total high; when
    an ``excess`` model is supplied, its learned per-bucket correction is subtracted. The
    correction is fitted in `excess_model.py` on priced pretokens hidden from the table, so
    it never sees an evaluation document.
    """
    chunks = chunks_of(text)
    if not chunks:
        return None
    total = 0
    for chunk in chunks:
        known = table.get(chunk)
        if known is not None:
            total += known
            continue
        value = predict.predict(chunk, table, k_of)
        if value is None:
            return None
        if excess is not None:
            pieces = predict.greedy_segment(chunk, table)
            if pieces is not None:
                value -= excess.get(bucket(len(pieces), chunk), 0)
        total += value
    for left, right in pairwise(chunks):
        total -= k_of(left, right)
    return max(total, floor)


def build_models(table: Mapping[str, int]) -> tuple[Callable[[str, str], int], int]:
    """Backoff join-cost model mined from the table, plus the modal fallback."""
    from collections import Counter, defaultdict  # noqa: PLC0415  # reason: needed by this function alone

    joins = predict.mine_joins(table)
    buckets: dict[int, dict[tuple[str, str], list[int]]] = {w: defaultdict(list) for w in WIDTHS}
    for left, right, cost in joins:
        for width in WIDTHS:
            buckets[width][predict.window_key(left, right, width)].append(cost)

    def modal(values: list[int]) -> int:
        counts = Counter(values)
        best = max(counts.values())
        return min(v for v, n in counts.items() if n == best)

    models = {w: {k: modal(v) for k, v in t.items()} for w, t in buckets.items()}
    fallback = modal([c for _, _, c in joins])

    def k_of(left: str, right: str) -> int:
        return predict.backoff_k(left, right, models, fallback)

    return k_of, len(joins)


def training_table() -> dict[str, int]:
    """Everything measured, minus this evaluation's answers, with the guard asserted.

    The blocklist accumulated across evaluations, so it holds different kinds of entry. The
    answers for THIS evaluation are the 147 whole-line counts of the five fresh documents —
    those must stay out, absolutely. The rest are needed-strings of two *earlier* holdout
    documents, plus any lines `evaluate_broad.py --score` has added; most of the needed-strings
    are ordinary domain pretokens (`' tokenizer'`, `' corpus'`).

    Keeping a pretoken out because some unrelated document once needed it would understate
    the result, so any entry outside this evaluation's answers is readmitted on one condition:
    it is in the `harvested` list of `pretoken-frequency.json`, from the markdown harvest,
    which read 8,087 markdown files and excluded all five held-out documents by path. For
    those five documents that membership is an independent occurrence: the harvest would have
    found the pretoken with none of them in existence. It is not independent of
    `evaluate_broad.py`'s lines, which are sampled from the harvest corpus, so a broad line
    that is itself a single pretoken can be the sole source of its own harvest entry.
    Anything failing the membership test (phrases, and whole lines that are not themselves a
    harvested pretoken) stays blocked.
    """
    cache = load_cache()
    blocked = set(json.loads((REPO / "research" / "holdout-blocklist.json").read_text(encoding="utf-8")))
    answers = {
        t for doc in json.loads(PREDICTIONS.read_text(encoding="utf-8")).values() for t in doc["unseen"]
    }
    estate = set(
        json.loads((REPO / "research" / "pretoken-frequency.json").read_text(encoding="utf-8"))["harvested"]
    )
    readmitted = (blocked - answers) & estate
    withheld = blocked - readmitted

    train = {s: v for s, v in cache.items() if s not in withheld}
    print("=== LEAKAGE GUARD ===")
    print(f"  cache {len(cache):,} | blocklist {len(blocked):,}")
    print(f"  this evaluation's answers (never admitted) : {len(answers):,}")
    print(f"  legacy entries readmitted via markdown harvest: {len(readmitted):,}")
    print(f"  withheld from training                      : {len(withheld):,}")
    print(f"  training table                              : {len(train):,}")
    if set(train) & answers:
        raise SystemExit("leakage detected - an answer line is in the training table")
    print("  training n answers = 0  CLEAN")
    return train


def predict_all() -> int:
    train = training_table()
    floor = min(train.values())
    print("\nmining joins ...", flush=True)
    k_of, njoins = build_models(train)
    print(f"  {njoins:,} join observations")

    model_path = REPO / "research" / "excess-model.json"
    excess = json.loads(model_path.read_text(encoding="utf-8"))["buckets"] if model_path.exists() else None
    print(f"  excess model: {len(excess) if excess else 0} buckets")

    payload: dict[str, dict[str, Any]] = {}
    print(f"\n{'document':<36}{'lines':>7}{'priced':>8}{'flat':>8}")
    for name in DOCUMENTS:
        path = PARENT / name
        if not path.exists():
            continue
        lines = corpus.countable(corpus.split_lines(corpus.read_corpus(path)))
        unseen = [line.text for line in lines if line.text not in train]
        hier = {t: price(t, train, k_of, floor) for t in unseen}
        flat = {t: predict.predict(t, train, k_of, floor=floor) for t in unseen}
        corrected = {t: price(t, train, k_of, floor, excess=excess) for t in unseen}
        payload[name] = {
            "unseen": unseen,
            "hierarchical": hier,
            "flat": flat,
            "corrected": corrected,
        }
        nh = sum(1 for v in hier.values() if v is not None)
        nf = sum(1 for v in flat.values() if v is not None)
        print(f"{name:<36}{len(unseen):>7,}{nh:>8,}{nf:>8,}")

    PREDICTIONS.write_text(json.dumps(payload), encoding="utf-8")
    print(f"\npredictions frozen to {PREDICTIONS.relative_to(REPO)} (no truth fetched yet)")
    return 0


def score() -> int:
    from mdtokval import creds, prewarm  # noqa: PLC0415  # see: deferred-oracle-import
    from mdtokval.pool import OraclePool, post_count_tokens  # noqa: PLC0415  # see: deferred-oracle-import
    from mdtokval.store import CountCache  # noqa: PLC0415  # see: deferred-oracle-import

    payload = json.loads(PREDICTIONS.read_text(encoding="utf-8"))
    wanted = sorted({t for doc in payload.values() for t in doc["unseen"]})
    pool = OraclePool(creds.load_slots(), http_count=post_count_tokens)
    cache = CountCache(REPO / "results" / "oracle-cache.jsonl", pool.count)
    missing = cache.missing(wanted)
    print(f"truth needed for {len(wanted):,} lines ({len(missing):,} unmeasured) ...", flush=True)
    if missing:
        prewarm.prime(cache, missing, workers=prewarm.worker_count(len(pool.live_labels)))

    print(f"\n{'document':<32}{'lines':>7}{'flat':>15}{'pretoken':>15}{'+excess':>15}{'MAE':>8}")
    totals = {"n": 0, "h": 0, "f": 0, "c": 0, "err": 0, "true": 0, "pred": 0, "cpred": 0}
    for name, doc in payload.items():
        truth = {t: cache.raw(t) for t in doc["unseen"]}

        def exact(key: str, _doc: Any = doc, _truth: Any = truth) -> int:
            return sum(1 for t, v in _doc[key].items() if v is not None and v == _truth[t])

        hexact, fexact = exact("hierarchical"), exact("flat")
        cexact = exact("corrected") if "corrected" in doc else hexact
        best = doc.get("corrected", doc["hierarchical"])
        errs = [abs(v - truth[t]) for t, v in best.items() if v is not None]
        n = len(doc["unseen"])
        print(
            f"{name:<32}{n:>7,}{fexact:>9,} {fexact / max(n, 1):>4.0%}{hexact:>9,} {hexact / max(n, 1):>4.0%}"
            f"{cexact:>9,} {cexact / max(n, 1):>4.0%}{sum(errs) / max(len(errs), 1):>8.3f}"
        )
        totals["n"] += n
        totals["h"] += hexact
        totals["f"] += fexact
        totals["c"] += cexact
        totals["true"] += sum(truth.values())
        totals["pred"] += sum(v for v in doc["hierarchical"].values() if v is not None)
        totals["cpred"] += sum(v for v in best.values() if v is not None)

    print(
        f"{'COMBINED':<32}{totals['n']:>7,}{totals['f']:>9,} {totals['f'] / totals['n']:>4.0%}"
        f"{totals['h']:>9,} {totals['h'] / totals['n']:>4.0%}{totals['c']:>9,} {totals['c'] / totals['n']:>4.0%}"
    )
    for label, key in (("pretoken", "pred"), ("+excess ", "cpred")):
        drift = (totals[key] - totals["true"]) / totals["true"]
        print(f"\n  document-total drift {label}: {totals[key]:,} vs true {totals['true']:,}  ({drift:+.3%})")
    print(f"  calls spent scoring : {pool.stats.calls:,}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--score", action="store_true", help="measure truth and score frozen predictions")
    args = parser.parse_args(argv)
    return score() if args.score else predict_all()


if __name__ == "__main__":
    sys.exit(main())
