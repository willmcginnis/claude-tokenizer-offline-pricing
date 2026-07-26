"""Integration checks against the real parent project and the live oracle.

Deselected by default (``-m 'not integration'``). Run with::

    .venv/bin/pytest -m integration

These verify the two assumptions the whole validation rests on, neither of which can be
established from this repo alone:

1. **The spy really does recover the parent's chunk sequence.** Everything about
   pre-warming and calibration depends on the recorded request list being exactly the
   chunks ``reconstructed_count`` will use. If the parent's implementation ever changes so
   that counts steer control flow, this test fails and the method needs revisiting.
2. **The credential slots reach the oracle.** A liveness check over the keychain path.
"""

from __future__ import annotations

import re

import pytest

from mdtokval import creds, kmap, spy
from mdtokval.parent import load_encode, load_reconstructor
from mdtokval.pool import OraclePool, post_count_tokens

pytestmark = pytest.mark.integration

SAMPLE = "The `o200k` regex at `~/.claude/skills/` costs **$19.99** — see line 42."


@pytest.fixture(scope="module")
def reconstruct():
    return load_reconstructor().reconstructed_count


class TestSpyRecoversChunks:
    def test_recorded_requests_concatenate_back_to_the_normalized_text(self, reconstruct):
        chunks = spy.required_strings(reconstruct, SAMPLE, kmap.saturated_kmap())
        # The parent collapses whitespace runs to single spaces before pretokenizing.
        expected = re.sub(r"\s+", " ", SAMPLE).strip()
        assert "".join(chunks) == expected

    def test_a_saturated_map_suppresses_all_boundary_measurement(self, reconstruct):
        # With every type known, the request list is chunks only — no `a+b` concatenations.
        # That is what makes the recorded list usable as the chunk sequence.
        saturated = spy.required_strings(reconstruct, SAMPLE, kmap.saturated_kmap())
        partial = spy.required_strings(reconstruct, SAMPLE, {})
        assert len(partial) > len(saturated)
        assert "".join(saturated) == re.sub(r"\s+", " ", SAMPLE).strip()

    def test_the_request_list_is_stable_across_runs(self, reconstruct):
        first = spy.required_strings(reconstruct, SAMPLE, kmap.saturated_kmap())
        second = spy.required_strings(reconstruct, SAMPLE, kmap.saturated_kmap())
        assert first == second

    def test_markdown_produces_boundary_types_the_parent_map_lacks(self, reconstruct):
        shipped = load_reconstructor().KMAP
        boundary_type = load_encode().boundary_type
        chunks = spy.required_strings(reconstruct, SAMPLE, kmap.saturated_kmap())
        seen = {t for t, _, _ in kmap.classify_pairs(chunks, boundary_type)}
        assert seen - set(shipped), "expected markdown to exercise types outside the shipped KMAP"


class TestSlotsReachTheOracle:
    def test_every_configured_slot_answers(self):
        slots = creds.load_slots()
        assert slots
        for slot in slots:
            pool = OraclePool([slot], http_count=post_count_tokens)
            assert pool.count("A") == 7, f"slot {slot.label} disagreed on the one-char baseline"

    def test_the_one_char_baseline_is_seven(self):
        pool = OraclePool(creds.load_slots(), http_count=post_count_tokens)
        assert pool.count("A") == 7
