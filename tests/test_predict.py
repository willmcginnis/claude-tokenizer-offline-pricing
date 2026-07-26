from __future__ import annotations

import pytest

from mdtokval import predict

TABLE = {"a": 7, "b": 7, "c": 7, "ab": 8, "abc": 9, "x": 7, "hello": 9, " world": 9}


class TestWindowKey:
    def test_takes_width_chars_from_each_side(self):
        assert predict.window_key("hello", "world", 2) == ("lo", "wo")

    def test_short_sides_contribute_what_they_have(self):
        assert predict.window_key("a", "b", 3) == ("a", "b")


class TestBackoffK:
    MODELS = {  # noqa: RUF012  # reason: read-only fixture, never mutated by these tests
        4: {("ello", "worl"): 4},
        2: {("lo", "wo"): 5},
        1: {("o", "w"): 6},
    }

    def test_prefers_the_widest_matching_window(self):
        assert predict.backoff_k("hello", "world", self.MODELS, 99) == 4

    def test_falls_back_to_a_narrower_window(self):
        # No 4-window for this pair, but the 2-window matches.
        assert predict.backoff_k("bello", "wor", self.MODELS, 99) == 5

    def test_falls_back_again_to_the_narrowest(self):
        assert predict.backoff_k("zzzo", "wxy", self.MODELS, 99) == 6

    def test_uses_the_constant_when_nothing_matches(self):
        assert predict.backoff_k("qqq", "zzz", self.MODELS, 99) == 99

    def test_skips_widths_absent_from_the_models(self):
        assert predict.backoff_k("hello", "world", {2: {("lo", "wo"): 5}}, 99) == 5


class TestGreedySegment:
    def test_prefers_the_longest_available_piece(self):
        # "abc" is in the table, so it must not be split into "ab" + "c".
        assert predict.greedy_segment("abc", TABLE) == ["abc"]

    def test_falls_back_to_shorter_pieces(self):
        assert predict.greedy_segment("aba", TABLE) == ["ab", "a"]

    def test_single_piece_when_the_whole_string_is_known(self):
        assert predict.greedy_segment("hello", TABLE) == ["hello"]

    def test_declines_on_an_unknown_character(self):
        # Declining matters: a guessed price would be indistinguishable from a real one.
        assert predict.greedy_segment("aQa", TABLE) is None

    def test_declines_rather_than_partially_segmenting(self):
        assert predict.greedy_segment("abZ", TABLE) is None

    def test_max_piece_limits_the_lookahead(self):
        assert predict.greedy_segment("abc", TABLE, max_piece=1) == ["a", "b", "c"]

    def test_empty_string_segments_to_nothing(self):
        assert predict.greedy_segment("", TABLE) == []


class TestPredict:
    def test_single_known_piece_returns_its_price(self):
        assert predict.predict("hello", TABLE, lambda a, b: 7) == 9

    def test_composes_pieces_minus_join_costs(self):
        # "aba" -> ["ab", "a"]: 8 + 7 - 6 = 9
        assert predict.predict("aba", TABLE, lambda a, b: 6) == 9

    def test_subtracts_one_cost_per_join(self):
        # max_piece=1 forces ["a","b","c"] -> three pieces, two joins
        got = predict.predict("abc", TABLE, lambda a, b: 5, max_piece=1)
        assert got == 7 + 7 + 7 - 5 - 5

    def test_passes_the_actual_neighbours_to_the_join_function(self):
        seen: list[tuple[str, str]] = []

        def k(a, b):
            seen.append((a, b))
            return 0

        predict.predict("aba", TABLE, k)
        assert seen == [("ab", "a")]

    def test_declines_when_segmentation_declines(self):
        assert predict.predict("aQa", TABLE, lambda a, b: 7) is None


class TestMineJoins:
    def test_derives_a_join_from_a_known_split(self):
        # f(a)+f(b)-f(ab) = 7+7-8 = 6
        assert ("a", "b", 6) in predict.mine_joins(TABLE)

    def test_skips_splits_whose_halves_are_unpriced(self):
        joins = predict.mine_joins({"xy": 8, "x": 7})
        assert joins == []

    def test_ignores_single_characters(self):
        assert predict.mine_joins({"a": 7}) == []

    def test_respects_the_length_cap(self):
        assert predict.mine_joins(TABLE, max_length=2) == [("a", "b", 6)]

    def test_yields_every_split_point(self):
        table = {"abc": 9, "a": 7, "b": 7, "c": 7, "ab": 8, "bc": 8}
        pairs = {(a, b) for a, b, _ in predict.mine_joins(table)}
        assert ("a", "bc") in pairs
        assert ("ab", "c") in pairs


class TestEvaluate:
    def test_scores_exact_matches_and_baseline(self):
        truth = {"p": 10, "q": 12, "r": 14}
        ev = predict.evaluate(truth, lambda s: {"p": 10, "q": 99, "r": 14}[s], needed=10)
        assert (ev.predicted, ev.exact, ev.declined) == (3, 2, 0)
        assert ev.known == 7
        assert ev.baseline == 0.7
        assert ev.overall == 0.9
        assert ev.novel_rate == pytest.approx(2 / 3)

    def test_declined_predictions_are_not_scored_as_wrong(self):
        # They still count against `overall`, because they leave the string unpriced.
        truth = {"p": 10, "q": 12}
        ev = predict.evaluate(truth, lambda s: 10 if s == "p" else None, needed=4)
        assert (ev.predicted, ev.exact, ev.declined) == (1, 1, 1)
        assert ev.overall == 0.75

    def test_mean_absolute_error(self):
        truth = {"p": 10, "q": 10}
        ev = predict.evaluate(truth, lambda s: 12 if s == "p" else 10, needed=2)
        assert ev.mean_absolute_error == 1.0

    def test_empty_truth_does_not_divide_by_zero(self):
        ev = predict.evaluate({}, lambda s: 1, needed=0)
        assert (ev.novel_rate, ev.baseline, ev.overall, ev.mean_absolute_error) == (0.0, 0.0, 0.0, 0.0)


class TestImpossiblePredictions:
    def test_flags_a_prediction_below_the_floor(self):
        assert predict.impossible_predictions([("a", 6), ("b", 7)], floor=7) == [("a", 6)]

    def test_clean_when_everything_is_at_or_above_the_floor(self):
        assert predict.impossible_predictions([("a", 7), ("b", 99)], floor=7) == []


class TestFloorClamp:
    """The floor is a measured property of the oracle: f(s) >= 7 over 120,985 strings.

    A prediction below it is certainly wrong, so clamping strictly improves the estimate.
    Caught by the impossibility check: a thinly-supported window gave k=10 where the truth
    was 7, driving ' finite' to 6.
    """

    def test_clamps_a_sub_floor_prediction_up(self):
        # two pieces at 7 each, an absurd join cost of 20 => raw -6
        got = predict.predict("ab", TABLE, lambda a, b: 20, max_piece=1, floor=7)
        assert got == 7

    def test_leaves_a_valid_prediction_untouched(self):
        assert predict.predict("aba", TABLE, lambda a, b: 6, floor=7) == 9

    def test_without_a_floor_the_raw_value_is_returned(self):
        # keeping the unclamped path is what lets the impossibility check detect bugs
        assert predict.predict("ab", TABLE, lambda a, b: 20, max_piece=1) == -6

    def test_declining_still_declines_with_a_floor(self):
        assert predict.predict("aQa", TABLE, lambda a, b: 7, floor=7) is None
