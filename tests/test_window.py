from __future__ import annotations

from mdtokval import window


class TestWindowKey:
    def test_takes_two_chars_from_each_side(self):
        assert window.window_key("hello", "world") == ("lo", "wo")

    def test_short_chunks_contribute_what_they_have(self):
        assert window.window_key("a", "b") == ("a", "b")

    def test_width_is_configurable(self):
        assert window.window_key("hello", "world", width=3) == ("llo", "wor")

    def test_distinguishes_space_before_digit_from_space_before_letter(self):
        # The whole point of the finer key: the coarse boundary TYPE calls both of these
        # L|S, which is exactly the conflation that costs the type-keyed method 157 tokens.
        assert window.window_key("since", " 202") != window.window_key("since", " cla")


class TestBuildTable:
    def test_learns_k_per_window(self):
        raw = {"ab": 8, " cd": 9, "ab cd": 10}
        table = window.build_table([["ab", " cd"]], raw)
        assert table == {("ab", " c"): 7}

    def test_first_observation_of_a_window_wins(self):
        # Both junctions share the window ("ab", " c") but merge at different cost, so the
        # second must NOT overwrite the first. (Distinct windows would leave the
        # already-seen branch unexercised and make this test vacuous.)
        raw = {"ab": 8, " cd": 9, "ab cd": 10, " ce": 9, "ab ce": 11}
        table = window.build_table([["ab", " cd"], ["ab", " ce"]], raw)
        assert window.window_key("ab", " cd") == window.window_key("ab", " ce")
        assert table == {("ab", " c"): 7}

    def test_distinct_windows_each_get_an_entry(self):
        raw = {"ab": 8, " cd": 9, "ab cd": 10, "xb": 8, "xb cd": 11}
        table = window.build_table([["ab", " cd"], ["xb", " cd"]], raw)
        assert table == {("ab", " c"): 7, ("xb", " c"): 6}

    def test_a_sequence_without_junctions_teaches_nothing(self):
        assert window.build_table([["alone"]], {"alone": 8}) == {}


class TestReconstruct:
    def test_composes_from_chunk_counts_and_table(self):
        table = {("ab", " c"): 7}
        got = window.reconstruct(["ab", " cd"], {"ab": 8, " cd": 9}, table)
        assert got.total == 10
        assert got.covered

    def test_a_single_chunk_needs_no_table(self):
        got = window.reconstruct(["solo"], {"solo": 8}, {})
        assert (got.total, got.junctions) == (8, 0)
        assert got.covered

    def test_declines_rather_than_guessing_on_a_novel_window(self):
        # Reporting None keeps a novel window out of the accuracy figure entirely; folding
        # in a guess would let low coverage masquerade as high error.
        got = window.reconstruct(["ab", " cd"], {"ab": 8, " cd": 9}, {})
        assert got.total is None
        assert (got.novel_windows, got.junctions) == (1, 1)
        assert not got.covered

    def test_counts_every_novel_window_not_just_the_first(self):
        chunks = ["ab", " cd", " ef"]
        got = window.reconstruct(chunks, dict.fromkeys(chunks, 8), {})
        assert got.novel_windows == 2

    def test_partial_coverage_still_declines(self):
        table = {("ab", " c"): 7}
        got = window.reconstruct(["ab", " cd", " ef"], {"ab": 8, " cd": 9, " ef": 9}, table)
        assert got.total is None
        assert got.novel_windows == 1

    def test_empty_input_declines(self):
        got = window.reconstruct([], {}, {})
        assert (got.total, got.junctions) == (None, 0)


class TestStringsForTable:
    def test_collects_both_sides_and_the_merge(self):
        assert window.strings_for_table([["ab", " cd"]]) == ["ab", " cd", "ab cd"]

    def test_deduplicates_across_sequences(self):
        assert window.strings_for_table([["ab", " cd"], ["ab", " cd"]]) == ["ab", " cd", "ab cd"]

    def test_a_sequence_without_junctions_needs_nothing(self):
        assert window.strings_for_table([["alone"]]) == []


class TestRawK:
    def test_is_the_merge_saving_in_raw_space(self):
        assert window.raw_k("ab", " cd", {"ab": 8, " cd": 9, "ab cd": 10}) == 7


class TestJunctions:
    def test_pairs_adjacent_chunks(self):
        assert window.junctions(["a", "b", "c"]) == [("a", "b"), ("b", "c")]

    def test_one_chunk_has_none(self):
        assert window.junctions(["a"]) == []


class TestMergeUnmeasurable:
    def test_folds_a_leading_whitespace_run_into_the_next_chunk(self):
        # Indented markdown produces exactly this; the oracle rejects "  " on its own.
        assert window.merge_unmeasurable(["  ", "item"]) == ["  item"]

    def test_folds_an_interior_whitespace_run_forward(self):
        assert window.merge_unmeasurable(["a", "\t", "b"]) == ["a", "\tb"]

    def test_folds_a_trailing_run_backward_since_it_has_no_successor(self):
        assert window.merge_unmeasurable(["a", "  "]) == ["a  "]

    def test_accumulates_consecutive_whitespace_chunks(self):
        assert window.merge_unmeasurable([" ", "\t", "x"]) == [" \tx"]

    def test_leaves_measurable_chunks_untouched(self):
        assert window.merge_unmeasurable(["ab", " cd"]) == ["ab", " cd"]

    def test_an_all_whitespace_sequence_yields_nothing_to_measure(self):
        # `corpus.countable` excludes such lines upstream, but the function must not
        # invent a chunk out of nowhere if one ever reaches it.
        assert window.merge_unmeasurable(["  ", "\t"]) == []

    def test_empty_input_stays_empty(self):
        assert window.merge_unmeasurable([]) == []

    def test_every_returned_chunk_is_measurable(self):
        for chunks in ([" ", "a", "  ", "b", " "], ["x"], ["  ", "y"]):
            assert all(c.strip() for c in window.merge_unmeasurable(chunks))

    def test_concatenation_is_preserved(self):
        chunks = [" ", "a", "\t\t", "b", "  "]
        assert "".join(window.merge_unmeasurable(chunks)) == "".join(chunks)


AUDIT_TABLE = {("ab", " c"): 7}
AUDIT_RAW = {"ab": 8, " cd": 9, "ab cd": 10, " ce": 9, "ab ce": 11, "zz": 8, "zz cd": 10}


class TestAuditJunctions:
    def test_counts_a_correct_prediction(self):
        audit = window.audit_junctions([["ab", " cd"]], AUDIT_TABLE, AUDIT_RAW)
        assert (audit.correct, audit.wrong, audit.novel) == (1, 0, 0)
        assert audit.accuracy == 1.0
        assert audit.coverage == 1.0

    def test_counts_a_wrong_prediction_and_keeps_it_for_inspection(self):
        # Same window as the table entry, but this junction really merges at 6.
        audit = window.audit_junctions([["ab", " ce"]], AUDIT_TABLE, AUDIT_RAW)
        assert (audit.correct, audit.wrong, audit.novel) == (0, 1, 0)
        assert audit.mispredictions == (("ab", " ce", 7, 6),)
        assert audit.accuracy == 0.0

    def test_counts_a_novel_window_separately_from_a_wrong_answer(self):
        # A novel window is missing data, not a failure of the model; conflating them
        # would understate accuracy exactly where coverage is thin.
        audit = window.audit_junctions([["zz", " cd"]], AUDIT_TABLE, AUDIT_RAW)
        assert (audit.correct, audit.wrong, audit.novel) == (0, 0, 1)
        assert audit.coverage == 0.0
        assert audit.accuracy == 0.0

    def test_novel_windows_are_excluded_from_accuracy(self):
        audit = window.audit_junctions([["ab", " cd"], ["zz", " cd"]], AUDIT_TABLE, AUDIT_RAW)
        assert (audit.covered, audit.total) == (1, 2)
        assert audit.accuracy == 1.0
        assert audit.coverage == 0.5

    def test_caps_how_many_mispredictions_it_retains(self):
        seqs = [["ab", " ce"]] * 10
        audit = window.audit_junctions(seqs, AUDIT_TABLE, AUDIT_RAW, keep=3)
        assert audit.wrong == 10
        assert len(audit.mispredictions) == 3

    def test_no_junctions_at_all_reports_zeroes_rather_than_dividing_by_zero(self):
        audit = window.audit_junctions([["solo"]], AUDIT_TABLE, AUDIT_RAW)
        assert (audit.total, audit.accuracy, audit.coverage) == (0, 0.0, 0.0)
