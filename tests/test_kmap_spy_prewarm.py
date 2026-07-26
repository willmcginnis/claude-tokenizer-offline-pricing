from __future__ import annotations

import sys

import pytest
from conftest import boundary_type

from mdtokval import kmap, parent, prewarm, spy
from mdtokval.store import CountCache


class TestBoundaryTypeEnumeration:
    def test_covers_every_class_pairing(self):
        assert len(kmap.all_boundary_types()) == 16
        assert "L|D" in kmap.all_boundary_types()

    def test_saturated_map_covers_every_type(self):
        saturated = kmap.saturated_kmap()
        assert set(saturated) == set(kmap.all_boundary_types())

    def test_saturated_map_covers_whatever_the_classifier_emits(self):
        # The spy pass depends on this: any type the classifier can produce must be a
        # lookup hit, or reconstruction takes its measure-a-new-type branch instead.
        chunks = ["o", "200", "k", " is", " 3", ".", "14", "**", " bold"]
        saturated = kmap.saturated_kmap()
        for btype, _, _ in kmap.classify_pairs(chunks, boundary_type):
            assert btype in saturated

    def test_saturated_map_value_is_configurable(self):
        assert set(kmap.saturated_kmap(3).values()) == {3}


class TestClassifyAndHistogram:
    def test_classifies_each_adjacent_pair(self):
        assert kmap.classify_pairs(["ab", " cd"], boundary_type) == [("L|S", "ab", " cd")]

    def test_single_chunk_has_no_boundaries(self):
        assert kmap.classify_pairs(["only"], boundary_type) == []

    def test_histogram_accumulates_across_sequences(self):
        hist = kmap.type_histogram([["ab", " cd"], ["ef", " gh", " ij"]], boundary_type)
        assert hist == {"L|S": 3}

    def test_markdown_identifiers_produce_letter_digit_boundaries(self):
        # `o200k` is the motivating case: the parent's shipped map has neither L|D nor D|L.
        hist = kmap.type_histogram([["o", "200", "k"]], boundary_type)
        assert hist == {"L|D": 1, "D|L": 1}


class TestSamplePairs:
    def test_caps_each_type_at_the_requested_count(self):
        # Word suffixes are letters, not digits: a trailing digit would make these D|S
        # boundaries instead, which is precisely the markdown-shaped case under test.
        seqs = [[f"w{c}", f" x{c}", f" y{c}"] for c in "abcdefghij"]
        pairs = kmap.sample_pairs_by_type(seqs, boundary_type, per_type=5)
        assert len(pairs["L|S"]) == 5

    def test_a_trailing_digit_changes_the_boundary_type(self):
        pairs = kmap.sample_pairs_by_type([["w0", " x"]], boundary_type, per_type=5)
        assert set(pairs) == {"D|S"}

    def test_collects_distinct_pairs_not_repeated_occurrences(self):
        # The same pair measured twice cannot reveal within-type variance.
        seqs = [["ab", " cd"]] * 6
        pairs = kmap.sample_pairs_by_type(seqs, boundary_type, per_type=5)
        assert pairs["L|S"] == [("ab", " cd")]

    def test_returns_nothing_for_types_that_never_occur(self):
        pairs = kmap.sample_pairs_by_type([["ab", " cd"]], boundary_type, per_type=5)
        assert set(pairs) == {"L|S"}


class TestKMeasurement:
    def test_k_is_the_merge_saving_at_a_junction(self):
        raw = {"ab": 8, " cd": 9, "ab cd": 10}
        assert kmap.measure_k("ab", " cd", raw) == 7

    def test_summary_flags_a_constant_type(self):
        raw = {"a": 8, " b": 8, "a b": 9, "c": 8, " d": 8, "c d": 9}
        summary = kmap.summarize_k({"L|S": [("a", " b"), ("c", " d")]}, raw)["L|S"]
        assert summary.is_constant
        assert summary.distinct == (7,)
        assert summary.modal == 7

    def test_summary_flags_a_varying_type(self):
        raw = {"a": 8, " b": 8, "a b": 9, "c": 8, " d": 8, "c d": 10}
        summary = kmap.summarize_k({"L|S": [("a", " b"), ("c", " d")]}, raw)["L|S"]
        assert not summary.is_constant
        assert summary.distinct == (6, 7)

    def test_modal_breaks_ties_toward_the_smaller_value(self):
        summary = kmap.KSummary("L|S", (6, 7))
        assert summary.modal == 6

    def test_modal_picks_the_most_common_value(self):
        assert kmap.KSummary("L|S", (6, 7, 7)).modal == 7

    def test_types_with_no_sampled_pairs_are_omitted(self):
        assert kmap.summarize_k({"L|S": []}, {}) == {}


class TestFreezeAndDisagree:
    def test_adds_only_types_the_parent_map_lacks(self):
        base = {"L|S": 7}
        summaries = {"L|S": kmap.KSummary("L|S", (6,)), "L|D": kmap.KSummary("L|D", (5,))}
        frozen, added = kmap.freeze_kmap(base, summaries)
        assert added == ["L|D"]
        assert frozen == {"L|S": 7, "L|D": 5}

    def test_never_overwrites_a_shipped_value(self):
        # The parent's constants were learned on other corpora; keeping them keeps the
        # evaluation independent of the file under test.
        base = {"L|S": 7}
        frozen, _ = kmap.freeze_kmap(base, {"L|S": kmap.KSummary("L|S", (6,))})
        assert frozen["L|S"] == 7

    def test_disagreement_is_reported_rather_than_silently_applied(self):
        base = {"L|S": 7}
        clashes = kmap.disagreements(base, {"L|S": kmap.KSummary("L|S", (6,))})
        assert clashes == [("L|S", 7, (6,))]

    def test_no_disagreement_when_measurement_matches(self):
        assert kmap.disagreements({"L|S": 7}, {"L|S": kmap.KSummary("L|S", (7, 7))}) == []

    def test_new_types_are_not_disagreements(self):
        assert kmap.disagreements({}, {"L|D": kmap.KSummary("L|D", (5,))}) == []


class FakeReconstruct:
    """Mimics the parent's request pattern: every chunk, then any unseen-type merges."""

    def __init__(self, chunks, unknown_pairs=()):
        self.chunks = chunks
        self.unknown_pairs = unknown_pairs

    def __call__(self, text, oracle, kmap):
        for chunk in self.chunks:
            oracle.raw(chunk)
        for left, right in self.unknown_pairs:
            oracle.raw(left)
            oracle.raw(right)
            oracle.raw(left + right)
        return 0


class TestSpy:
    def test_recording_oracle_returns_a_constant_and_records_order(self):
        oracle = spy.RecordingOracle(stub=5)
        assert [oracle.raw("a"), oracle.raw("b")] == [5, 5]
        assert oracle.requested == ["a", "b"]

    def test_required_strings_is_the_chunk_sequence_when_no_type_is_unknown(self):
        chunks = ["the", " quick", " brown"]
        assert spy.required_strings(FakeReconstruct(chunks), "x", kmap.saturated_kmap()) == chunks

    def test_required_strings_includes_merges_for_unknown_boundary_types(self):
        recon = FakeReconstruct(["a", " b"], unknown_pairs=[("a", " b")])
        got = spy.required_strings(recon, "x", {})
        assert got == ["a", " b", "a", " b", "a b"]

    def test_duplicate_chunks_are_recorded_once_per_request(self):
        assert spy.required_strings(FakeReconstruct(["a", "a"]), "x", {}) == ["a", "a"]

    def test_distinct_preserves_first_seen_order(self):
        assert spy.distinct([" b", "a", " b", "c", "a"]) == [" b", "a", "c"]

    def test_distinct_of_nothing_is_nothing(self):
        assert spy.distinct([]) == []


class TestPrewarm:
    def test_worker_count_scales_with_live_slots(self):
        assert prewarm.worker_count(3, requests_per_slot=4) == 12

    def test_worker_count_never_drops_below_one(self):
        assert prewarm.worker_count(0, requests_per_slot=4) == 4

    def test_measures_every_uncached_string(self, tmp_path):
        cache = CountCache(tmp_path / "c.jsonl", len)
        assert prewarm.prime(cache, ["aa", "bbb", "aa"], workers=3) == 2
        assert (cache.peek("aa"), cache.peek("bbb")) == (2, 3)

    def test_is_a_no_op_when_everything_is_cached(self, tmp_path):
        cache = CountCache(tmp_path / "c.jsonl", len)
        cache.raw("aa")
        assert prewarm.prime(cache, ["aa"], workers=2) == 0

    def test_reports_progress_at_the_requested_interval_and_at_the_end(self, tmp_path):
        cache = CountCache(tmp_path / "c.jsonl", len)
        seen: list[tuple[int, int]] = []
        prewarm.prime(
            cache,
            [f"w{i}" for i in range(5)],
            workers=2,
            progress=lambda done, total: seen.append((done, total)),
            progress_every=2,
        )
        assert seen == [(2, 5), (4, 5), (5, 5)]

    def test_propagates_a_measurement_failure_rather_than_reporting_partial_results(self, tmp_path):
        def explode(_s: str) -> int:
            raise RuntimeError("oracle down")

        cache = CountCache(tmp_path / "c.jsonl", explode)
        with pytest.raises(RuntimeError, match="oracle down"):
            prewarm.prime(cache, ["a"], workers=2)


class TestParentShim:
    def test_raises_a_clear_error_when_the_parent_project_is_absent(self, tmp_path):
        with pytest.raises(parent.ParentMissingError, match="not found"):
            parent.ensure_on_path(tmp_path / "nowhere")

    def test_puts_src_and_scripts_on_the_path_once(self, tmp_path):
        (tmp_path / "src").mkdir()
        (tmp_path / "scripts").mkdir()
        before = list(sys.path)
        try:
            parent.ensure_on_path(tmp_path)
            parent.ensure_on_path(tmp_path)
            assert sys.path.count(str(tmp_path / "src")) == 1
            assert sys.path.count(str(tmp_path / "scripts")) == 1
        finally:
            sys.path[:] = before
