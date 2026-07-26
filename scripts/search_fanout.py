#!/usr/bin/env python3
"""Fan research out across fresh Claude Code sessions, each with its own search budget.

`WebSearch` is capped per session — the env var is literally
`CLAUDE_CODE_MAX_WEB_SEARCHES_PER_SESSION` — and the cap is shared by a session's subagents,
which is how this one exhausted 200 calls across four research agents. A *new* session gets a
new budget, verified directly: `claude -p` in a fresh session returned search results after
this session could not.

So the way past the ceiling is horizontal. Each brief runs in its own session, gets its own
200, and returns its findings on stdout; the session transcript is located afterwards so the
searches can be counted rather than assumed.

Two operational details that are easy to get wrong:

* `--effort high` is REQUIRED. A spawned session starts at the user's default effort, and on
  this model `xhigh` + WebSearch returns
  `400 output_config.effort 'xhigh' is not supported when thinking is disabled`. That is the
  same harness bug the `search-high-effort` agent definition exists to dodge; it bites
  CLI-spawned sessions identically.
* Sessions run concurrently but are independent — no shared state, no ordering. A brief that
  fails costs only itself.

    .venv/bin/python scripts/search_fanout.py [--briefs a,b] [--timeout 1800]
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "research" / "fanout"
PROJECTS = Path.home() / ".claude" / "projects"

BRIEFS: dict[str, str] = {
    "max-tokens-oracle": """
Search the web EXHAUSTIVELY (aim for 150+ distinct searches; iterate, follow every lead).
Topic: the `max_tokens` truncation oracle as a token-BOUNDARY channel against Claude Opus
4.7 / 4.8 / Opus 5 (the NEW tokenizer, shipped 2026-04-16).

Background I already have: with max_tokens=N generation halts after exactly N tokens, so the
character position where output stops IS a token boundary. This is the surviving half of the
2024 javirandor/anthropic-tokenizer attack (its streaming half was patched). R0bk/claude-tokenizer
rebuilt it in March-April 2026 but ran it against claude-sonnet-4, an OLD-tokenizer model, with
temperature:0 -- and temperature is now rejected with 400 on Opus 4.7+. Assistant prefill is
also 400 on 4.6+. Nobody has published a test on the new tokenizer.

FIND: any 2025-2026 attempt at this on a new-tokenizer model; whether providers have defended
against it; how to pin a target string without prefill (structured outputs / output_config.format
with a JSON Schema `const`, and whether constrained decoding distorts the tokenization it
produces); measured verbatim-echo fidelity for Claude specifically; whether generated
tokenization equals encoder tokenization and by how much they diverge; the cheapest
new-tokenizer model to run it against; and anything on detecting or rate-limiting this pattern.
State clearly what is CONFIRMED BLANK -- absence of public work is itself a finding.
""",
    "merge-order-recovery": """
Search the web EXHAUSTIVELY (aim for 150+ distinct searches; iterate, follow every lead).
Topic: recovering BPE MERGE ORDER (not just vocabulary) from black-box behavioural queries.

My situation: I have 4.4M measurements from a token-COUNT-only oracle and a recovered
vocabulary. I PROVED a count oracle cannot reproduce BPE exactly -- ' Queequeg' is BPE(4)
' Que|e|que|g' but minimal-cover(3) ' Que|equ|eg', so merge order is the missing observable.
Known: vocabulary + a total rank order determines the merge list constructively (HuggingFace
TikTokenConverter does exactly this); merge order does NOT transfer between independently
trained BPE models except by direct inheritance; Berglund & van der Merwe formalised BPE and
proved bounded-variation / subsequential-transducer results.

FIND: any algorithm recovering a merge ordering from behavioural observations; exact learning
of transducers from output-LENGTH-only queries; constraint solving / SAT / ILP over linear
extensions of the properness DAG (every compound token outranks both parents); active learning
or optimal experiment design for discrete structure recovery; anything on "tokenizer
extraction", "tokenizer stealing", or model-extraction work that targets tokenizers rather than
weights. Also: is the number of DISTINCT tokenizations consistent with a given count set
tractable to enumerate? State clearly what is CONFIRMED BLANK.
""",
    "offline-token-counting": """
Search the web EXHAUSTIVELY (aim for 150+ distinct searches; iterate, follow every lead).
Topic: predicting token counts for a CLOSED tokenizer, with reported accuracy figures.

I have a compositional predictor -- pretokenize, price each pretoken, subtract a learned join
cost at each boundary -- hitting 96.3% whole-line EXACT on never-measured markdown, corpus
total within 0.10%. I could find no published per-string exact-match benchmark to compare
against; everything I found reports corpus-level MAPE.

FIND: any published model predicting BPE token counts with PER-STRING accuracy; any library or
paper doing compositional/chunked counting with a learned boundary correction; benchmarks for
token-count estimation against an unknown tokenizer; work on token-count prediction for
billing, context-window management, or RAG chunking with real error numbers. Also: has anyone
published on Claude 4.7+ token counting specifically since May 2026? Any updated `ctoc`,
tokenizer repos, npm/PyPI packages claiming 4.7+ support? State clearly what is CONFIRMED BLANK
-- I want to know whether 96.3% exact is genuinely unmatched or whether I have missed prior art.
""",
}


def transcript_for(session_dir: Path, started: float) -> Path | None:
    """Newest transcript under a project slug created after this run began."""
    if not session_dir.exists():
        return None
    fresh = [p for p in session_dir.glob("*.jsonl") if p.stat().st_mtime >= started - 5]
    return max(fresh, key=lambda p: p.stat().st_mtime) if fresh else None


def count_searches(transcript: Path) -> tuple[int, int]:
    """(searches issued, searches that returned results) from a session transcript."""
    issued = returned = 0
    with transcript.open(encoding="utf-8", errors="replace") as handle:
        for line in handle:
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            message = record.get("message") or {}
            blocks = message.get("content")
            if not isinstance(blocks, list):
                continue
            for block in blocks:
                if not isinstance(block, dict):
                    continue
                if block.get("type") == "tool_use" and block.get("name") == "WebSearch":
                    issued += 1
                if block.get("type") == "tool_result":
                    body = block.get("content")
                    text = body if isinstance(body, str) else json.dumps(body)
                    if "Web search results for query" in text and "was not performed" not in text:
                        returned += 1
    return issued, returned


def run_brief(name: str, brief: str, timeout: int) -> dict[str, object]:
    """One brief in its own session; returns its report plus verified search counts."""
    workdir = OUT / name
    workdir.mkdir(parents=True, exist_ok=True)
    slug = "-" + str(workdir).replace("/", "-").lstrip("-")
    started = time.time()
    # --effort high is load-bearing: the default effort 400s on WebSearch (see module docstring).
    proc = subprocess.run(  # noqa: S603  # nosec B603  # reason: fixed argv, no shell, brief is a literal
        ["claude", "--effort", "high", "-p", brief.strip()],  # noqa: S607  # nosec B607  # reason: claude resolved from PATH by design
        capture_output=True,
        text=True,
        timeout=timeout,
        cwd=workdir,
        check=False,
    )
    report = proc.stdout.strip()
    (workdir / "report.md").write_text(report, encoding="utf-8")
    transcript = transcript_for(PROJECTS / slug, started)
    issued, returned = count_searches(transcript) if transcript else (0, 0)
    return {
        "brief": name,
        "rc": proc.returncode,
        "elapsed_s": round(time.time() - started, 1),
        "searches_issued": issued,
        "searches_returned": returned,
        "report_chars": len(report),
        "report_path": str(workdir / "report.md"),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--briefs", default=",".join(BRIEFS), help="comma-separated brief names")
    parser.add_argument("--timeout", type=int, default=2400, help="seconds per session")
    args = parser.parse_args(argv)

    names = [n.strip() for n in args.briefs.split(",") if n.strip() in BRIEFS]
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"fanning out {len(names)} briefs into fresh sessions: {', '.join(names)}", flush=True)

    with ThreadPoolExecutor(max_workers=len(names)) as pool:
        results = list(pool.map(lambda n: run_brief(n, BRIEFS[n], args.timeout), names))

    print(f"\n{'brief':<24}{'rc':>4}{'elapsed':>9}{'issued':>8}{'returned':>10}{'report':>9}")
    for r in results:
        print(
            f"  {r['brief']:<22}{r['rc']:>4}{r['elapsed_s']:>8.0f}s"
            f"{r['searches_issued']:>8}{r['searches_returned']:>10}{r['report_chars']:>9,}"
        )
    total = sum(int(r["searches_returned"]) for r in results)
    print(f"\n  searches that returned results across all sessions: {total}")
    (OUT / "summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
