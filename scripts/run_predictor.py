#!/usr/bin/env python3
"""Reproduce the zero-oracle predictor result.

Trains on a table frozen before the held-out documents were ever measured, predicts every
string those documents need, and scores against ground truth. Makes NO oracle calls: the
point is that a count can be produced with none.

    .venv/bin/python scripts/run_predictor.py

Inputs (all produced by earlier phases, all in-repo):
  results/oracle-cache.jsonl   every measured value of f
  research/train-keys.json     the training table, frozen before held-out measurement
  research/holdout-truth.json  ground truth for held-out document 1
  research/holdout2-*.json     ground truth + needed-set for held-out document 2
"""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import TYPE_CHECKING, Any

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from mdtokval import predict  # noqa: E402  # see: import-after-syspath

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

RESEARCH = REPO / "research"
RESULTS = REPO / "results"
WIDTHS = (4, 3, 2, 1)
HOLDOUT_1_NEEDED = 5989


def load_cache() -> dict[str, int]:
    table: dict[str, int] = {}
    with (RESULTS / "oracle-cache.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            try:
                record: Any = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(record, dict):
                table[record["s"]] = record["n"]
    return table


def _modal(values: Sequence[int]) -> int:
    """Most common value; ties broken toward the SMALLER cost, deterministically.

    Ties must not be broken by dict iteration order or the reported accuracy wobbles between
    runs. Smaller is the safer side: under-subtracting a join cannot push a prediction below
    the oracle floor, which is exactly the failure the impossibility check caught.
    """
    counts = Counter(values)
    best = max(counts.values())
    return min(k for k, n in counts.items() if n == best)


def build_k_models(
    joins: Sequence[tuple[str, str, int]],
) -> tuple[dict[int, dict[tuple[str, str], int]], int]:
    """Modal join cost per boundary window, at each width, plus a global fallback."""
    buckets: dict[int, dict[tuple[str, str], list[int]]] = {w: defaultdict(list) for w in WIDTHS}
    for left, right, cost in joins:
        for width in WIDTHS:
            buckets[width][predict.window_key(left, right, width)].append(cost)
    models = {width: {key: _modal(vals) for key, vals in table.items()} for width, table in buckets.items()}
    return models, _modal([cost for _, _, cost in joins])


def report(name: str, evaluation: predict.Evaluation) -> None:
    print(f"\n  {name}")
    print(
        f"    needed {evaluation.needed:,} | known {evaluation.known:,} | "
        f"novel {evaluation.needed - evaluation.known:,} | declined {evaluation.declined}"
    )
    print(
        f"    novel exact  {evaluation.exact:,}/{evaluation.predicted:,} = "
        f"{evaluation.novel_rate:.1%}   MAE {evaluation.mean_absolute_error:.3f}"
    )
    print(
        f"    baseline {evaluation.baseline:.1%}  ->  predictor {evaluation.overall:.1%}   "
        f"(+{100 * (evaluation.overall - evaluation.baseline):.1f} pts)"
    )


def load_holdouts(cache: Mapping[str, int], train_keys: set[str]) -> list[tuple[str, dict[str, int], int]]:
    first = json.loads((RESEARCH / "holdout-truth.json").read_text(encoding="utf-8"))
    needed2 = json.loads((RESEARCH / "holdout2-needed.json").read_text(encoding="utf-8"))
    second = json.loads((RESEARCH / "holdout2-truth.json").read_text(encoding="utf-8"))
    # Strings doc 2 needs that were novel at training time but got measured while scoring
    # doc 1 still count as novel here — they were not in the frozen table.
    second.update({s: cache[s] for s in needed2 if s not in train_keys and s not in second})
    return [("methodology.md", first, HOLDOUT_1_NEEDED), ("findings.md", second, len(needed2))]


def main() -> int:
    cache = load_cache()
    train_keys = set(json.loads((RESEARCH / "train-keys.json").read_text(encoding="utf-8")))
    table = {s: cache[s] for s in train_keys if s in cache}
    floor = min(cache.values())
    print(f"training table {len(table):,} strings (frozen)   |   oracle floor {floor}")

    joins = predict.mine_joins(table)
    models, fallback = build_k_models(joins)
    print(f"mined {len(joins):,} join observations   |   fallback k = {fallback}")

    def k_of(left: str, right: str) -> int:
        return predict.backoff_k(left, right, models, fallback)

    def predictor(text: str) -> int | None:
        return predict.predict(text, table, k_of, floor=floor)

    print("\n=== ZERO-ORACLE PREDICTOR — held-out evaluation ===")
    scored = [
        (name, predict.evaluate(truth, predictor, needed))
        for name, truth, needed in load_holdouts(cache, train_keys)
    ]
    for name, evaluation in scored:
        report(name, evaluation)

    known = sum(e.known for _, e in scored)
    exact = sum(e.exact for _, e in scored)
    needed = sum(e.needed for _, e in scored)
    attempted = sum(e.predicted for _, e in scored)
    print(
        f"\n  COMBINED: baseline {known / needed:.1%}  ->  predictor "
        f"{(known + exact) / needed:.1%}   novel-exact {exact / attempted:.1%}"
    )

    # The check that cannot be passed by luck — the analogue of the over-count test that
    # falsified the earlier vocabulary result. It fired once already; see predict.predict.
    raw = [
        (s, predict.predict(s, table, k_of))
        for _, truth, _ in load_holdouts(cache, train_keys)
        for s in truth
    ]
    unclamped = [(s, v) for s, v in raw if v is not None]
    bad_raw = predict.impossible_predictions(unclamped, floor)
    clamped = [(s, predictor(s)) for s, _ in unclamped]
    bad_final = predict.impossible_predictions([(s, v) for s, v in clamped if v is not None], floor)
    print("\n=== IMPOSSIBILITY CHECK (predictions below the oracle floor) ===")
    print(f"  unclamped : {len(bad_raw)}  {[s for s, _ in bad_raw[:3]]}")
    print(f"  shipped   : {len(bad_final)}  {'CLEAN' if not bad_final else bad_final[:3]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
