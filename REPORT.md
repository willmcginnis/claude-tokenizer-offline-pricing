# Pricing text against a closed tokenizer

### Reconstructing enough of Claude Opus 4.7+'s tokenizer to count tokens offline — what worked, what didn't, and what appears to be impossible

| | |
|---|---|
| **Version** | 0.1 |
| **Date** | 2026-07-25 |
| **Status** | **Open and ongoing.** Not a finished result. |
| **Target** | Claude Opus 4.7 / 4.8 / Opus 5 tokenizer (introduced 2026-04-16) |
| **Observable** | `POST /v1/messages/count_tokens` only |
| **Measurements** | ~4.4M strings |

This is an **experiment log**, published mid-stream rather than at a conclusion. It is shared
because the negative results are more useful than the positive one — eight well-motivated
approaches failed, several of them the ones the literature recommends — and because the
questions we could not answer appear to be genuinely unclaimed.

Corrections and contradicting measurements are welcome. Where we state a number, the method
that produced it is stated with it, so it can be argued with. Where we were wrong mid-project,
we have left the wrong version in the log rather than quietly replacing it, because the way
each error was caught turned out to matter more than the error.

---

## Summary

Anthropic does not publish a tokenizer for Claude. The only public handle is
`POST /v1/messages/count_tokens`, which takes a string and returns a single integer. It is
free and separately rate-limited, but it is a *scalar* oracle: no token IDs, no boundaries, no
probabilities.

We asked a narrow question — can you price a document offline, with no API call at
prediction time? — and got a workable answer for one domain:

| | |
|---|---:|
| never-measured lines priced **exactly** | **96.3%** |
| corpus-total drift | **−0.10%** |
| mean absolute error | **0.053 tokens/line** |
| oracle calls at prediction time | **0** |
| oracle calls to build the tables | ~4.4M |

The evaluation is 1,657 lines across 60 markdown documents that were never measured, with
predictions frozen to disk before any ground truth was fetched.

We also found that the approach has a **hard ceiling that is not a tuning problem**, and we
can say precisely where it comes from.

---

## Experiment log

Chronological, so the order of discovery is visible. Each entry names what changed and what it
cost.

| # | what we did | result |
|---|---|---|
| 1 | Validated an existing exact reconstruction against a new domain (dense technical markdown), 445 lines | 445/445 exact; the library was already correct, its *entry point* was stale |
| 2 | Built a zero-oracle predictor: segment into known pieces, subtract predicted join costs | 72.8% of needed strings, against a 22.8% lookup baseline |
| 3 | Attempted vocabulary recovery + minimal-cover DP | plateaued; then **falsified** by `' Queequeg'` — no vocabulary-only algorithm can reproduce BPE |
| 4 | Switched segmentation to **pretoken** boundaries | 42.9% → 89.8% whole-line exact on 5 never-measured documents |
| 5 | Harvested and measured the domain's full pretoken inventory (111,595 calls, 7.6 min) | the invariant appeared: lines are exact when all their pretokens are priced |
| 6 | Widened evaluation from 147 lines to 1,658 | 89.8% → 81.9%; the invariant was 93.86%, not the 100% the small sample suggested |
| 7 | Found a **unit mismatch** between harvester and pricer (whitespace-only pretokens) | 91.2% → 96.0%, declines 70 → 0 |
| 8 | Grew the join pool by 1.2M targeted measurements | 96.0% → 96.3%; first clearly diminishing return |
| 9 | Tested eight junction-model improvements (see below) | all eight lost to a plain modal lookup |
| 10 | Probed the o200k-pretokenizer hypothesis for 4.7 | **refuted**: tokens routinely merge across case boundaries |
| 11 | Cross-validated the vocabulary against an independent reconstruction | 81.1% agreement → found two real bugs → 93.9% |
| 12 | Ran the vocabulary campaign to candidate exhaustion, twice | 26,889 tokens, over-count 44.2%, zero-call pricing 39.6% |

---

## Setup

Write `f(s)` for what the endpoint returns. It is not the token count of `s`; it is

```
f(s) = E(s) + T(s)
```

where `T(s)` is what we want and `E(s)` is chat-framing overhead the endpoint adds. Everything
below is either about eliminating `E` or about composing `T`.

Two structural facts do the heavy lifting.

**Cross-chunk additivity.** For any split, `f(ab) = f(a) + f(b) − k(a,b)`, which *defines* a
join cost `k`. This is exact, not an approximation.

**BPE never merges across a pretoken boundary.** The pretokenizer splits text before BPE runs,
and merges cannot cross those splits. So if you decompose along pretoken boundaries, the joins
you have to price are exactly the ones the tokenizer treats as structural.

Composing over pretokens:

```
f(line) = Σ f(pretoken_i) − Σ k(pretoken_i, pretoken_i+1)
```

Both terms are learnable from measurements. The first is a lookup once you have measured the
pretoken. The second is the hard part.

---

## What worked

### 1. Pretoken boundaries are the right decomposition

Segmenting at pretoken boundaries rather than at "wherever the table happens to have a piece"
was worth more than any other single decision:

| | flat segmentation | over pretokens |
|---|---:|---:|
| whole-line exact | 42.9% | 89.8% |
| document-total drift | −2.41% | +0.02% |

The reason is mechanical: a flat segmentation invents joins that BPE would never make, and
each invented join is a guess. Pretoken joins are the ones the window model prices reliably.

### 2. Pretoken coverage is cheap, because pretokens are Zipf-distributed

A pretoken costs **one** oracle call and then recurs across every document that uses it. In a
corpus of 8,087 markdown files, the top 1,000 pretokens account for **61.9%** of all
occurrences; the full inventory is 179,899 distinct. Measuring the unpriced ones took 7.6
minutes at ~243 calls/s.

This reframes the cost model. "Cover the domain's pretokens" is a bounded, closable task in a
way that "measure enough strings" is not.

### 3. A unit mismatch was worth 5 points

The oracle rejects whitespace-only content, so the pricer folds whitespace-only pretokens into
a neighbour. Our harvester *dropped* them instead. On `|    86 | Elapsed time |` the harvester
priced `'86'` while the pricer asked for `'    86'` — we were measuring units the pricer never
requests and never measuring the ones it does. Fixing it: **91.2% → 96.0%**, declines 70 → 0.

Worth stating because it is invisible to every internal consistency check. Both halves were
individually correct; only their *interface* was wrong.

### 4. The join cost is data-limited, and the curve is measurable

Per-junction accuracy improves log-linearly with the number of observed joins:

| joins | whole-line exact | per-junction | miss rate |
|---:|---:|---:|---:|
| 418k | 73.6% | 98.62% | 1.38% |
| 1.67M | 84.8% | 99.26% | 0.74% |
| 6.68M | 93.8% | 99.711% | 0.29% |

The miss rate falls ~0.175 decades per doubling. A line is exact only if *every* junction is
right, so per-line accuracy is roughly per-junction accuracy raised to the junction count
(~20 for typical markdown) — which is why 99.7% per junction reads as ~94% per line.

---

## What did not work

This is the more useful half. Every item below was well-motivated, several were recommended by
the literature, and all were killed by measurement rather than argument.

| # | idea | result |
|---|---|---|
| 1 | separate model for mid-pretoken joins (different statistics — verified 10.3% disagreement) | 69.68% vs 71.41% |
| 2 | wider boundary windows (5, 6, 8 chars) | no change at any width |
| 3 | support-gated backoff (ignore thin buckets) | monotonically worse |
| 4 | one-sided join model, `k(a,b) = E(b)` | 62.43% vs 93.79% |
| 5 | Witten-Bell interpolation across window widths | 94.67% vs 96.43% |
| 6 | convolve per-junction distributions, take mode of the sum | 96.53% vs 96.68% |
| 7 | **token-pair** window instead of character window | 94.73% vs 96.43% |
| 8 | learned bias correction for novel pretokens | fires zero times on the evaluation |

Several of these deserve a note.

**(4) taught us the join is two-sided.** We derived `k(a,b) = E(b)` from the additivity
identity and shipped it. The derivation silently assumed `E(ab) = E(a)` — that appending
leaves the framing overhead untouched. It does not. The honest relation is
`k(a,b) = E(a) + E(b) − E(ab)`, and memoising the one-sided version across 301,007 chunks
covering 89.2% of junctions scored 62.43% against the two-sided window's 93.79%.

**(5) is the textbook prescription and it loses.** Chen & Goodman's central finding is that
backing off only when the higher-order count is zero handles low counts badly, and that
interpolation should win. We measured the opposite. The diagnosis: a width-4 bucket with two
observations is *sparse but accurate*, not overconfident — the exact four-character boundary
window is nearly deterministic for this quantity, and blending in coarser distributions
corrupts a signal that was already right.

**(6) is Bayes-optimal in theory.** A line is exact iff `Σk̂ = Σk`, not iff every junction is
individually right, so errors can cancel — and the mode does not commute with convolution.
Keeping full per-junction distributions and taking the argmax of their convolution is the
correct estimator for the actual objective. It made no difference, which means error
cancellation is not where the remaining loss lives.

**(7) is the one the literature specifically recommends, and it fails for a provable reason.**
BPE's compatibility rule is stated over *tokens*: whether two sequences can be concatenated
depends on the last token of one and the first token of the other. A fixed character window is
a lossy proxy. But computing "the last token" requires knowing BPE's segmentation, and BPE is
not longest-match — see the impossibility below. Our best available proxy is the longest
vocabulary suffix, which is exactly the wrong function. The token-pair key is also *coarser*
in practice (908,551 keys vs 6,361,702 character keys).

---

## What is impossible

**No vocabulary-only algorithm can reproduce BPE exactly.** Minimal-cover dynamic programming
over a recovered vocabulary is a lower bound on any segmentation, so it can only under-count —
but BPE is not a minimum-token tokenizer. Counterexample from our data:

```
' Queequeg'   BPE:            ' Que | e | que | g'     (4 tokens)
              minimal cover:  ' Que | equ | eg'        (3 tokens)
```

BPE applies merges in rank order, and rank order is not recoverable from counts. This is why
our vocabulary route plateaus at 39.6% zero-call pricing while pretoken composition reaches
96.3% — the composition never needs a vocabulary or a merge order at all.

The same fact blocks the token-pair feature above. The one improvement the literature
recommends requires the one observable a counting oracle provably cannot supply.

---

## What we learned about the tokenizer itself

These are structural probes from behaviour alone, using ~4.4M measurements.

### The framing overhead has at least three components

`E(s)` is not a constant. We found and fixed three error classes, each located by evidence:

**Trailing space or tab costs +1.** Mechanism: the framing after the content begins with
whitespace, and the pretokenizer's `\s+(?!\S)` rule is greedy-with-backtracking, so a trailing
space that is its own pretoken in isolation gets swallowed into a mixed space-and-newline
pretoken when framed. No token in either published Claude vocabulary mixes a space with a
newline (zero, in both), so it must split. Predictions verified against the oracle: N trailing
spaces cost **+1, never +N** (40/40 across runs of 1, 2, 3, 5, 8); trailing tabs the same (8/8).

**Trailing newlines and carriage returns cost 0** — silently stripped (0/8 for `\n`, `\n\n`,
`\r`). Our first fix keyed on `isspace()` and wrongly charged these +1.

**A multi-byte first character can be multiple tokens.** `E(c) = f(c) − 1` assumes one
character is one token; under byte-level fallback a character absent from the vocabulary costs
one token per byte, making the envelope one too high. This produced every impossible (sub-1)
count we saw.

### The 4.7 tokenizer change is not a pretokenizer change

Third-party measurement showed Opus 4.7's token-count regression is uneven — camelCase
identifiers **+51%** against ~0% for digits, whitespace, JSON and CJK. That profile fits a
`cl100k`→`o200k` pretokenizer switch almost too well, since o200k's case-aware branches would
force `get|User|Name` where cl100k keeps `getUserName` whole.

It is falsifiable: under o200k, **no token may span a lowercase→uppercase transition**. We
tested 86,661 such transitions. The naive test is noisy (at known boundaries it reads "boundary"
only 90.6% of the time; mid-word it still reads "boundary" 32.6% of the time), so we used only
the noise-immune signal — a join saving ≥2 tokens, which no ±1 framing effect can fake:

| position | unambiguous cross-merges |
|---|---:|
| real pretoken boundaries (control) | 0.63% |
| lowercase→uppercase transitions | **6.10%** |

A 9.7× enrichment, with unmistakable cases: `'User'|'Question'` saves 4 tokens,
`'Session'|'End'` saves 3. **Tokens routinely merge across case boundaries**, so the
pretokenizer is not o200k-style on this axis and the regression needs another explanation.

An independent reconstruction reached the same conclusion by a different route (see credits):
4.7's vocabulary is **99.986% a subset of 4.6's** — 2 genuinely novel tokens out of 14,036 —
with smoothly length-graded survival (99.7% of 1-character tokens survive, 15.1% at length 4,
0% at 15+). That is vocabulary *pruning*, not retraining and not a pretokenizer swap.

### Sandwich markers are not interchangeable

Wrapping a probe in a marker (`f(M + s + M)`) shields the string's edges from the framing. Which
marker matters more than we expected. Measured on 150 adjacent-pretoken pairs, counting how
concentrated the resulting join cost is:

| marker | single join value | boundary test: true | mid-word |
|---|---:|---:|---:|
| `«` | **96.7%** | 96.0% | 16.7% |
| `§`, `¶`, `~`, `␄` | 76.7% | — | — |
| `■`, `★` | — | 75.3% | 39.3% |

`«` is markedly better than the commonly-used `§`. Note that `■` and `★` were *predicted* to be
optimal by merge-surface analysis over published vocabularies (zero tokens starting or ending
with them) and measured far worse — those vocabularies hold 14k–38k entries against a true size
plausibly above 100k, so "zero measured merge surface" is a lower bound on safety, not a proof.

### Public tokenizer structure does not transfer

| test | result |
|---|---|
| cl100k / o200k / r50k tokens that are also single tokens for Claude 4.7+ | **7.0% / 7.7% / 8.5%** |
| knowing a public tokenizer's join delta, predicting ours | **+0.3 points** over a constant guess |

For calibration, the same vocabulary-mining strategy achieved a **46%** hit rate against Claude
4.x. A ~6× collapse — mining public vocabularies was a good strategy against the old tokenizer
and is a poor one now. The join-behaviour result is the more interesting negative: the
structurally analogous quantity in the structurally analogous algorithm carries essentially no
information about ours.

### Cross-validation against an independent reconstruction found bugs internal checks did not

This was the single highest-value methodological decision. Someone independently reconstructed
14,036 Opus 4.7 tokens by **sandwich probing**; we derive tokens by **envelope subtraction**.
Comparing on the 13,817 we had both measured: **81.1% agreement** initially.

The 19% disagreement was structured, not noise — **86% of it ended in whitespace** — which is
how we found the trailing-space class. Chasing the residue found the multi-token-first-character
class. Final agreement: **93.9%**, with impossible counts down from 285 to 4 (all four
explained by documented API behaviour: C0 control characters are stripped before counting).

Published *structure* did not transfer. Published *measurements of the same target, by a
different method*, transferred enormously — they were the only external falsifier available.

---

## What we have not tried

Stated plainly, because these are where we think the remaining value is.

**The `max_tokens` truncation oracle.** With `max_tokens: N`, generation halts after exactly N
tokens, so the character position where output stops *is* a token boundary. This is the
surviving half of a 2024 attack (its streaming half was patched) and was independently
reproduced in early 2026 — but only against an old-tokenizer model. Nobody has published a test
on 4.7+. It would supply the boundary information counting cannot. Two obstacles: it costs
inference rather than being free, and assistant prefill now returns 400 on 4.6+, so pinning a
target string requires structured outputs — which may itself distort the tokenization being
measured.

**Merge-order recovery as constraint satisfaction.** The target is not a merge *list* but a
*ranking*. A vocabulary already pins a large partial order for free: every compound token must
outrank both of its parents. Our measurements are then inequalities over linear extensions of
that DAG. We found no published work doing this.

**A learned join model with richer features.** Everything we tried was a lookup keyed on a
window. A gradient-boosted model over [per-width modal value, per-width support, per-width
entropy, agreement between widths, chunk lengths, character classes] is the obvious next step
and we have not run it.

**Domains other than markdown.** Every number here is markdown from one machine's document
tree. Code, prose, and non-Latin scripts are represented but not independently evaluated.

---

## Limitations

- **One domain, one corpus.** 60 documents, 1,657 lines, overwhelmingly from a single directory
  tree. We would not claim these numbers transfer to arbitrary text.
- **Table rows are a known weakness** — 87.3% against 95.8–98.8% for every other content type.
  Cause identified (pipe-adjacent boundary windows are near-absent from non-table prose, so
  they have thin training support) but not fixed; 1.2M additional targeted measurements moved
  it 0.7 points in the wrong direction, within noise.
- **The vocabulary is incomplete and we cannot say by how much.** 26,889 tokens recovered;
  over-count rate 44.2% on the minimal-cover test, meaning the vocabulary provably lacks tokens
  for 44% of sampled strings.
- **We do not have ground truth for the tokenizer**, only for the oracle. Every claim here is
  about `count_tokens` behaviour, which the documentation explicitly calls an estimate that
  "may include tokens added automatically by Anthropic for system optimizations."

---

## Reproducing

The measurement corpus is ~4.4M strings and is not published. The method is:

1. Harvest pretokens from a domain corpus, using the *pricer's* unit convention.
2. Measure each unpriced pretoken — one call each, Zipf-distributed, so the head is cheap.
3. Mine join observations: any measured string whose two halves are both measured yields an
   exact `k`.
4. Price by composition; predict `k` with a modal lookup keyed on the boundary window, backing
   off from 4 characters to 1.

The expensive part is (3). One call on the concatenation of two already-priced adjacent
pretokens buys one exact join observation, which is half the cost of a prefix/suffix pair and
lands on the boundary windows real documents actually contain.

---

## Credits and prior art

This work stands on two prior reconstructions, and would have been substantially wrong without
the second one to check against.

- **Rohan Gupta**, [`ctoc`](https://github.com/rohangpta/ctoc) —
  [writeup](https://grohan.co/2026/02/10/ctoc/). Invented the sandwich-probing method and
  recovered 38,360 tokens from Claude 4.x with ~277,000 calls. Also documented the API
  preprocessing quirks (trailing-newline stripping, control-character stripping) that explain
  our last four impossible counts.
- **freQuensy23-coder**,
  [`claude-opus-4-7-tokenizer`](https://github.com/freQuensy23-coder/claude-opus-4-7-tokenizer)
  — extended the method to 4.7, 14,036 tokens from ~1.37M probes, and established the
  4.7-is-a-subset-of-4.6 pruning result. Our cross-validation against this vocabulary found two
  real bugs in our own envelope model.
- **Javier Rando & Florian Tramèr**,
  [the Claude 3 tokenizer](https://spylab.ai/blog/claude-tokenizer/) — the original streaming
  extraction, and the `max_tokens` truncation idea.
- **Sander Land**,
  [tokencontributions](https://tokencontributions.substack.com/) — the observation that Claude's
  tokenizer is unusually whole-word-heavy, which explains why pruning long merges hit English
  and code far harder than CJK or Cyrillic.
- **Berglund & van der Merwe**, *Formalizing BPE Tokenization* (NCMA 2023,
  [arXiv:2309.08715](https://arxiv.org/abs/2309.08715)) — the truncation and bounded-variation
  results.
- **Vieira et al.**, *Language Models over Canonical Byte-Pair Encodings* (ICML 2025,
  [arXiv:2506.07956](https://arxiv.org/abs/2506.07956)) — canonicality is a bigram property,
  which is why additivity at a true token boundary is exact.

Anthropic's own guidance is worth repeating: `count_tokens` is documented as an estimate, it is
free, and it is separately rate-limited from message creation. Nothing here reflects any
non-public information.
