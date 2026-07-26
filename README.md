# claude-tokenizer-offline-pricing

**An open, ongoing experiment log:** how far can you get pricing text against Claude's
tokenizer when the only thing you can observe is a token *count*?

📄 **[Read the report → REPORT.md](REPORT.md)**

---

Anthropic does not publish a tokenizer for Claude. The only public handle is
`POST /v1/messages/count_tokens`, which returns a single integer — no token IDs, no
boundaries, no probabilities.

Working from ~4.4M measurements against that scalar oracle, this reached **96.3% of
never-measured lines priced exactly, with zero API calls at prediction time**, on one domain
(dense technical markdown).

The more useful content is the failures. **Eight** well-motivated approaches lost to a plain
modal lookup, several of them the ones the literature specifically recommends. One approach is
**provably** impossible with this observable, and the report says exactly why.

## What's here

| | |
|---|---|
| `REPORT.md` | The findings. Start here. |
| `src/mdtokval/` | Library: oracle pool, cache, predictor, envelope model |
| `scripts/` | The experiments, one per file, each documenting its own method |
| `tests/` | 100% branch coverage on the library |

## What's deliberately not here

**The measurement corpus.** ~4.4M oracle responses are not published — they are large,
model-version-specific, and regenerable from the method in `REPORT.md`. The scripts will not
run out of the box without it; they are published as documentation of method, not as a
turnkey tool.

## Status

**Open and ongoing.** Version 0.1, 2026-07-25. Corrections and contradicting measurements are
welcome — where a number appears, the method that produced it appears with it, so it can be
argued with. Several questions in the report are, as far as we could establish, unclaimed:
recovering merge order from a counting oracle has been published zero times.

## Standing on

This work would have been substantially wrong without two prior reconstructions to check
against — see the credits in [REPORT.md](REPORT.md#credits-and-prior-art). Particular thanks to
[rohangpta/ctoc](https://github.com/rohangpta/ctoc) for the sandwich-probing method and
[freQuensy23-coder/claude-opus-4-7-tokenizer](https://github.com/freQuensy23-coder/claude-opus-4-7-tokenizer),
whose independently-derived vocabulary found two real bugs in ours.

Nothing here reflects non-public information. `count_tokens` is a documented, free, publicly
rate-limited endpoint, and Anthropic's own documentation describes its output as an estimate.

## License

MIT
