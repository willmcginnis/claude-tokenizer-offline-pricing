from __future__ import annotations

import pytest

from mdtokval.jsonshape import as_array, as_int, as_object


class TestAsObject:
    def test_returns_the_dict_unchanged(self):
        assert as_object({"a": 1}) == {"a": 1}

    def test_empty_object_is_still_an_object(self):
        # Distinguishing {} from None matters: an empty accounts config is a real
        # (if useless) shape, not a parse failure.
        assert as_object({}) == {}

    @pytest.mark.parametrize("value", [None, [], "s", 3, True])
    def test_rejects_non_objects(self, value):
        assert as_object(value) is None


class TestAsArray:
    def test_returns_the_list_unchanged(self):
        assert as_array([1, 2]) == [1, 2]

    def test_empty_array_is_still_an_array(self):
        assert as_array([]) == []

    @pytest.mark.parametrize("value", [None, {}, "s", 3])
    def test_rejects_non_arrays(self, value):
        assert as_array(value) is None


class TestAsInt:
    def test_returns_the_int(self):
        assert as_int(7) == 7

    def test_zero_and_negatives_survive(self):
        assert as_int(0) == 0
        assert as_int(-2) == -2

    @pytest.mark.parametrize("value", [True, False])
    def test_rejects_booleans_despite_them_being_ints(self, value):
        # A JSON `true` where a token count belongs is corrupt data, not the number 1.
        assert as_int(value) is None

    @pytest.mark.parametrize("value", [None, "7", 7.0, [], {}])
    def test_rejects_everything_else(self, value):
        assert as_int(value) is None
