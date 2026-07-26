#!/usr/bin/env python3
"""Iterate targeted-substring vocabulary rounds until the over-count rate stops falling.

Minimal cover over a vocabulary is a *lower* bound on any segmentation, so ``cover(s) > T(s)``
is impossible and each occurrence is a proof that the vocabulary is missing at least one
token *of that string*. That makes over-counting strings a targeting signal, not just a
scoreboard: the missing token has to be one of their substrings.

A round therefore does four things.

1. Build the vocabulary from the measured table as ``{s : T(s) == 1}``.
2. Score a fixed sample for over-counts, which both reports the rate and collects the strings
   that prove a gap.
3. Take substrings of exactly those strings that the vocabulary does not already hold, and
   measure them. This is the "targeted" part — blind measurement spends calls on strings that
   prove nothing.
4. Re-report vocabulary size, over-count rate and zero-call pricing share.

It stops when the over-count rate stops falling, which is the stated success criterion rather
than a fixed round budget. The leakage audit is printed every round, not once.

    .venv/bin/python scripts/vocab_rounds.py [--rounds N] [--budget N]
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

from price_documents import load_cache  # noqa: E402  # see: import-after-syspath

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

RESEARCH = REPO / "research"
LOG = RESEARCH / "vocab-rounds-log.jsonl"
SAMPLE = 20_000
MAX_SUBSTRING = 12
WS_CANDIDATES = (5, 6, 7, 8, 9)


def envelope(table: Mapping[str, int]) -> tuple[dict[str, int], int]:
    """Per-first-character envelope, plus the whitespace-led value fitted by plausibility."""
    single = {c: v - 1 for c, v in table.items() if len(c) == 1}
    led = [s for s in table if s and s[0].isspace()]
    best = min(
        (sum(1 for s in led if not 1 <= table[s] - cand <= len(s.encode())), cand) for cand in WS_CANDIDATES
    )
    return single, best[1]


def measured_envelope(table: Mapping[str, int], prefix: int) -> dict[str, int]:
    """Boundary join cost keyed by the right side's first ``prefix`` characters.

    CORRECTION. An earlier version of this docstring claimed ``k(a,b) = E(b)`` exactly, from
    ``f(ab) = E(a) + T(a) + T(b)``. That derivation silently assumed ``E(ab) = E(a)`` — that
    appending ``b`` leaves the envelope's own cost untouched. It does not: envelope
    disturbance is a measured phenomenon in this project, where appending breaks the
    envelope's merge with a string's start. The honest relation at a boundary is

        k(a,b) = E(a) + E(b) - E(ab)

    so the join cost depends on BOTH sides, not the right one alone.

    The data says so unambiguously. Memoising ``E(b)`` per full right-chunk — 301,007 distinct
    chunks, covering 89.2% of junctions — scores 62.43% of whole lines against 93.79% for a
    two-sided character window. A one-sided model is not merely coarser; it is wrong about
    what the quantity depends on.

    What survives is the empirical part: keyed on the right side's leading characters, one
    character explains 85.3% of these costs, two explain 90.6%, three add 0.2 more, and longer
    prefixes add nothing. That is a useful description of a one-sided approximation, not a
    derivation of one.
    """
    from tokrecon.pretok import pretokenize  # noqa: PLC0415  # see: deferred-parent-import

    buckets: dict[str, Counter[int]] = {}
    for text, whole in table.items():
        if not 2 <= len(text) <= 30:
            continue
        position = 0
        for chunk in pretokenize(text):
            position += len(chunk)
            if not 0 < position < len(text):
                continue
            left, right = text[:position], text[position:]
            lv, rv = table.get(left), table.get(right)
            if lv is None or rv is None:
                continue
            for width in range(1, prefix + 1):
                buckets.setdefault(right[:width], Counter())[lv + rv - whole] += 1
    out: dict[str, int] = {}
    for key, counts in buckets.items():
        best = max(counts.values())
        out[key] = min(v for v, n in counts.items() if n == best)
    return out


SANDWICH = "«"


def multi_token_chars(table: Mapping[str, int], marker: str = SANDWICH) -> set[str]:
    """Characters POSITIVELY MEASURED to cost more than one token, without external data.

    ``E(c) = f(c) - 1`` assumes a single character is a single token. For a multi-byte
    character absent from the vocabulary that is false — byte-level BPE falls back to one
    token per byte — and the envelope comes out one too high, which is what produced every
    impossible (sub-1) token count in this project.

    Detection uses the sandwich: wrapping a probe in a marker replaces the chat framing as the
    thing the probe's edges interact with, and ``g(x) = f(marker + x + marker)`` has a constant
    offset ``C``. ``C`` is read off ASCII letters, which are certainly one token each, and any
    character with ``g(c) - C == 1`` is then a single token.

    Cross-checked against an independently published Opus 4.7 vocabulary on 1,200 non-ASCII
    characters: the two methods agree on 1,199 of them (99.9%). The detector is kept
    self-contained rather than reading that vocabulary, so this project does not inherit
    another reconstruction's errors.
    """
    baseline = Counter(
        table[marker + c + marker] - 1 for c in "abcdefghijklmnopqrstuvwxyz" if marker + c + marker in table
    )
    if not baseline:
        return set()
    offset = baseline.most_common(1)[0][0]
    # Returns characters POSITIVELY SHOWN to cost two or more tokens. Returning the
    # single-token set instead would be a trap: absence from it conflates "measured and
    # multi-token" with "never probed", and the correction would then be charged to every
    # untested character. That mistake cost 13 points of agreement when it was made.
    return {
        c
        for c in {s[0] for s in table if s}
        if (probe := marker + c + marker) in table and table[probe] - offset >= 2
    }


def resolver(
    single: Mapping[str, int],
    ws: int,
    measured: Mapping[str, int] | None,
    prefix: int,
    multi: set[str] | None = None,
) -> Callable[[str], int | None]:
    """Envelope lookup: longest measured prefix first, then the single-character fallback."""

    def resolve(text: str) -> int | None:
        if not text:
            return None
        if measured is not None:
            for width in range(min(prefix, len(text)), 0, -1):
                value = measured.get(text[:width])
                if value is not None:
                    return value
        base = ws if text[0].isspace() else single.get(text[0])
        if base is None:
            return None
        # A trailing space or tab perturbs the seam at the END of the string, which an
        # envelope keyed on text[0] structurally cannot see. Found by cross-validating against
        # an independently reconstructed Opus 4.7 vocabulary: 86% of the disagreements ended
        # in whitespace, and we counted every one as 2 where the other method said 1.
        #
        # The mechanism is a pretokenizer seam, not an envelope term, and it was verified
        # against the oracle: the framing after the content begins with whitespace, so a
        # trailing space is swallowed into a mixed space-newline pretoken, and no token mixes
        # a space with a newline — so it must split, costing exactly one extra token. The
        # prediction that N trailing spaces cost +1 rather than +N holds exactly (40/40 across
        # runs of 1, 2, 3, 5 and 8), as does the same for tabs (8/8).
        #
        # Newlines and carriage returns are the exception and must be stripped FIRST: the API
        # silently discards them, so they cost nothing (measured 0/8 for "\n", "\n\n", "\r").
        # An earlier version of this correction keyed on `text[-1].isspace()` and so charged
        # +1 for a trailing newline that costs nothing.
        # A first character that is itself multiple tokens makes `E(c) = f(c) - 1` one too
        # high; see `single_token_chars`. Correcting it removes essentially every impossible
        # count (211 -> 8) and lifts agreement with an independent reconstruction to 93.3%.
        if multi is not None and text[0] in multi:
            base -= 1
        trailing = text.rstrip("\n\r")
        return base + 1 if trailing[-1:] in {" ", "\t"} else base

    return resolve


def tokens_of(text: str, table: Mapping[str, int], env_of: Callable[[str], int | None]) -> int | None:
    if not text:
        return None
    env = env_of(text)
    return None if env is None else table[text] - env


def minimal_cover(text: str, vocab: set[str], longest: int) -> int | None:
    """Fewest vocabulary tokens covering ``text``; ``None`` if it cannot be covered."""
    infinity = float("inf")
    best: list[float] = [0] + [infinity] * len(text)
    for i in range(1, len(text) + 1):
        for j in range(max(0, i - longest), i):
            if best[j] + 1 < best[i] and text[j:i] in vocab:
                best[i] = best[j] + 1
    return None if best[-1] == infinity else int(best[-1])


def build_vocab(table: Mapping[str, int], env_of: Callable[[str], int | None]) -> set[str]:
    return {t for t in table if tokens_of(t, table, env_of) == 1}


def audit_quiet(cache: Mapping[str, int]) -> dict[str, int]:
    """Training table with this evaluation's answers withheld, without printing."""
    blocked = set(json.loads((RESEARCH / "holdout-blocklist.json").read_text(encoding="utf-8")))
    estate = set(json.loads((RESEARCH / "pretoken-frequency.json").read_text(encoding="utf-8"))["harvested"])
    answers = set(json.loads((RESEARCH / "holdout-truth.json").read_text(encoding="utf-8")))
    withheld = blocked - ((blocked - answers) & estate)
    return {s: v for s, v in cache.items() if s not in withheld}


def audit(cache: Mapping[str, int]) -> dict[str, int]:
    blocked = set(json.loads((RESEARCH / "holdout-blocklist.json").read_text(encoding="utf-8")))
    estate = set(json.loads((RESEARCH / "pretoken-frequency.json").read_text(encoding="utf-8"))["harvested"])
    answers = set(json.loads((RESEARCH / "holdout-truth.json").read_text(encoding="utf-8")))
    withheld = blocked - ((blocked - answers) & estate)
    train = {s: v for s, v in cache.items() if s not in withheld}
    print(
        f"  LEAKAGE AUDIT: cache {len(cache):,} | withheld {len(withheld):,} | training {len(train):,}",
        end="",
    )
    if set(train) & answers:
        raise SystemExit("leakage detected - refusing to report")
    print(" | training n answers = 0 CLEAN")
    return train


def measure_round(
    table: Mapping[str, int],
    vocab: set[str],
    env_of: Callable[[str], int | None],
    sample: list[str],
) -> tuple[float, float, list[str]]:
    """Over-count and uncoverable rates on a FIXED denominator, plus the gap-proving strings.

    The denominator is the whole scorable sample, not just the strings the vocabulary happens
    to cover. Excluding uncoverable strings makes the metric move for the wrong reason: as the
    vocabulary grows, longer strings become coverable and enter the denominator, and they are
    much harder (over-count runs 25% at <=7 characters against 75% at 16-23). A rate computed
    over a shifting denominator can rise while the vocabulary strictly improves, which is
    exactly what the first campaign run reported.

    Uncoverable is itself evidence of a gap -- the vocabulary cannot price the string at all --
    so it is reported alongside rather than silently dropped.
    """
    longest = max(len(v) for v in vocab)
    over: list[str] = []
    scorable = uncoverable = 0
    for text in sample:
        truth = tokens_of(text, table, env_of)
        if truth is None or not 1 <= truth <= len(text.encode()):
            continue
        scorable += 1
        cover = minimal_cover(text, vocab, longest)
        if cover is None:
            uncoverable += 1
            over.append(text)
            continue
        if cover > truth:
            over.append(text)
    if not scorable:
        return 0.0, 0.0, []
    covered_over = len(over) - uncoverable
    return covered_over / scorable, uncoverable / scorable, over


def pricing_share(vocab: set[str], env_of: Callable[[str], int | None]) -> float:
    """Share of a held-out document's needed strings priced exactly with zero calls."""
    truth = json.loads((RESEARCH / "holdout-truth.json").read_text(encoding="utf-8"))
    longest = max(len(v) for v in vocab)
    hit = 0
    for text, actual in truth.items():
        env = env_of(text)
        if env is None:
            continue
        cover = minimal_cover(text, vocab, longest)
        if cover is not None and env + cover == actual:
            hit += 1
    return hit / len(truth)


def candidates(strings: list[str], vocab: set[str], cache: Mapping[str, int], budget: int) -> list[str]:
    """Substrings of gap-proving strings that are neither known tokens nor already measured.

    Whitespace-only pieces are dropped: the endpoint rejects them outright ("text content
    blocks must contain non-whitespace text"), so measuring one aborts the round rather than
    returning a value.
    """
    seen: Counter[str] = Counter()
    for text in strings:
        for start in range(len(text)):
            for end in range(start + 2, min(len(text), start + MAX_SUBSTRING) + 1):
                piece = text[start:end]
                if piece.strip() and piece not in vocab and piece not in cache:
                    seen[piece] += 1
    return [p for p, _ in seen.most_common(budget)]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=8, help="maximum rounds")
    parser.add_argument("--budget", type=int, default=120_000, help="strings measured per round")
    parser.add_argument(
        "--envelope-prefix",
        type=int,
        default=0,
        help="chars of measured-envelope keying (0 = original single-character model)",
    )
    args = parser.parse_args(argv)

    from mdtokval import creds, prewarm  # noqa: PLC0415  # see: deferred-oracle-import
    from mdtokval.pool import OraclePool, post_count_tokens  # noqa: PLC0415  # see: deferred-oracle-import
    from mdtokval.store import CountCache  # noqa: PLC0415  # see: deferred-oracle-import

    pool = OraclePool(creds.load_slots(), http_count=post_count_tokens)
    store = CountCache(REPO / "results" / "oracle-cache.jsonl", pool.count)
    workers = prewarm.worker_count(len(pool.live_labels))

    # Drawn ONCE, outside the loop. Sampling per round from a shared generator gives each
    # round a DIFFERENT sample, so the stopping comparison would be between two different
    # populations rather than between two vocabularies. The first run did exactly that.
    rng = random.Random(5)  # noqa: S311  # nosec B311  # reason: fixed sample so rounds are comparable, not cryptographic
    first = load_cache()
    sample = rng.sample(
        [s for s in audit_quiet(first) if 2 <= len(s) <= 40],
        min(SAMPLE, len(first)),
    )
    previous = None
    for round_no in range(1, args.rounds + 1):
        cache = load_cache()
        train = audit(cache)
        single, ws = envelope(train)
        measured = measured_envelope(train, args.envelope_prefix) if args.envelope_prefix else None
        env_of = resolver(single, ws, measured, args.envelope_prefix, multi_token_chars(train))
        vocab = build_vocab(train, env_of)
        rate, uncov, over = measure_round(train, vocab, env_of, sample)
        share = pricing_share(vocab, env_of)
        print(
            f"ROUND {round_no}: vocabulary {len(vocab):,} | over-count {rate:.3%} "
            f"| uncoverable {uncov:.3%} | zero-call pricing {share:.1%} | gap-proving {len(over):,}",
            flush=True,
        )
        with LOG.open("a", encoding="utf-8") as handle:
            handle.write(
                json.dumps(
                    {
                        "round": round_no,
                        "vocab": len(vocab),
                        "over_count": rate,
                        "uncoverable": uncov,
                        "pricing_share": share,
                        "table": len(train),
                    }
                )
                + "\n"
            )

        if previous is not None and rate >= previous:
            print(
                f"\nSTOP: over-count {rate:.3%} did not fall below {previous:.3%} — the rate has stopped falling."
            )
            return 0
        previous = rate

        targets = candidates(over, vocab, cache, args.budget)
        if not targets:
            print("\nSTOP: no unmeasured substrings left to target.")
            return 0
        print(f"  targeting {len(targets):,} substrings of gap-proving strings ...", flush=True)
        prewarm.prime(store, targets, workers=workers)
        print(f"  table now {store.size:,} | {pool.stats.calls:,} calls so far", flush=True)

    print("\nreached the round limit with the rate still falling")
    return 0


if __name__ == "__main__":
    sys.exit(main())
