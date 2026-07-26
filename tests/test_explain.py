from __future__ import annotations

from conftest import boundary_type

from mdtokval import explain

KMAP = {"L|S": 7, "L|L": 7, "L|P": 6}


def raw_for(pairs: dict[tuple[str, str], int], singles: dict[str, int]) -> dict[str, int]:
    """Build a raw-count table where each pair merges at the requested K."""
    table = dict(singles)
    for (left, right), k in pairs.items():
        table[left + right] = singles[left] + singles[right] - k
    return table


class TestResiduals:
    def test_reports_nothing_when_every_boundary_matches_its_constant(self):
        raw = raw_for({("ab", " cd"): 7}, {"ab": 8, " cd": 9})
        assert explain.residuals(["ab", " cd"], boundary_type, KMAP, raw) == []

    def test_reports_a_boundary_that_merges_more_cheaply_than_assumed(self):
        # The camelCase case: L|L assumed 7, actually 4.
        raw = raw_for({("Task", "Create"): 4}, {"Task": 8, "Create": 8})
        [item] = explain.residuals(["Task", "Create"], boundary_type, KMAP, raw)
        assert (item.btype, item.assumed, item.actual, item.delta) == ("L|L", 7, 4, -3)

    def test_reports_a_boundary_that_merges_less_cheaply_than_assumed(self):
        raw = raw_for({("Pre", "Tool"): 8}, {"Pre": 8, "Tool": 8})
        [item] = explain.residuals(["Pre", "Tool"], boundary_type, KMAP, raw)
        assert item.delta == 1

    def test_a_single_chunk_has_no_boundaries(self):
        assert explain.residuals(["alone"], boundary_type, KMAP, {"alone": 8}) == []

    def test_keeps_the_offending_chunks_for_verbatim_reporting(self):
        raw = raw_for({("mac", "OS"): 3}, {"mac": 8, "OS": 8})
        [item] = explain.residuals(["mac", "OS"], boundary_type, KMAP, raw)
        assert (item.left, item.right) == ("mac", "OS")


class TestAggregation:
    def test_explained_delta_sums_the_residuals(self):
        items = [
            explain.Residual("L|L", "a", "B", assumed=7, actual=4),
            explain.Residual("L|L", "c", "D", assumed=7, actual=5),
        ]
        assert explain.explained_delta(items) == -5

    def test_explained_delta_of_nothing_is_zero(self):
        assert explain.explained_delta([]) == 0

    def test_opposing_residuals_cancel(self):
        # A line can be exact while still containing two mis-priced boundaries.
        items = [
            explain.Residual("L|L", "a", "B", assumed=7, actual=4),
            explain.Residual("L|L", "c", "D", assumed=7, actual=10),
        ]
        assert explain.explained_delta(items) == 0

    def test_delta_by_type_attributes_tokens_to_each_type(self):
        items = [
            explain.Residual("L|L", "a", "B", assumed=7, actual=4),
            explain.Residual("L|L", "c", "D", assumed=7, actual=5),
            explain.Residual("L|P", "e", ".", assumed=6, actual=7),
        ]
        assert explain.delta_by_type(items) == {"L|L": -5, "L|P": 1}

    def test_count_by_type_counts_boundaries_not_tokens(self):
        items = [
            explain.Residual("L|L", "a", "B", assumed=7, actual=4),
            explain.Residual("L|L", "c", "D", assumed=7, actual=5),
            explain.Residual("L|P", "e", ".", assumed=6, actual=7),
        ]
        assert explain.count_by_type(items) == {"L|L": 2, "L|P": 1}


class TestPairsNeedingMeasurement:
    def test_collects_both_sides_and_the_merge(self):
        got = explain.pairs_needing_measurement([["ab", " cd"]], boundary_type)
        assert got == ["ab", " cd", "ab cd"]

    def test_deduplicates_across_sequences(self):
        got = explain.pairs_needing_measurement([["ab", " cd"], ["ab", " cd"]], boundary_type)
        assert got == ["ab", " cd", "ab cd"]

    def test_a_sequence_without_boundaries_needs_nothing(self):
        assert explain.pairs_needing_measurement([["alone"]], boundary_type) == []
