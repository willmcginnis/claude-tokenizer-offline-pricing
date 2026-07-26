from __future__ import annotations

import re

import pytest
from hypothesis import given
from hypothesis import strategies as st

from mdtokval.whitespace import (
    ErrorSplit,
    SplitMismatchError,
    check_extra_term,
    collapsed_runs,
    normalize,
    split_error,
    whitespace_runs,
)

# The parent's forms, kept here verbatim as the reference the function-shaped
# implementations must match.


def parent_normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def parent_runs(text: str) -> list[str]:
    return re.findall(r"\s+", text)


TEXTY = st.text(alphabet=st.sampled_from(" \t\n\r\x0b\x0cabc.—é"), max_size=60)


class TestNormalizeMatchesTheParent:
    @given(TEXTY)
    def test_agrees_with_the_regex_form_on_arbitrary_input(self, text):
        assert normalize(text) == parent_normalize(text)

    @given(st.text(max_size=60))
    def test_agrees_on_unrestricted_unicode_too(self, text):
        assert normalize(text) == parent_normalize(text)

    def test_collapses_runs_and_trims_the_ends(self):
        assert normalize("  a \t\n b  ") == "a b"

    def test_empty_and_whitespace_only_normalize_to_empty(self):
        assert normalize("") == ""
        assert normalize(" \n\t ") == ""


class TestWhitespaceRunsMatchTheParent:
    @given(TEXTY)
    def test_agrees_with_the_regex_form_on_arbitrary_input(self, text):
        assert whitespace_runs(text) == parent_runs(text)

    def test_captures_leading_and_trailing_runs(self):
        assert whitespace_runs("  a  b  ") == ["  ", "  ", "  "]

    def test_no_whitespace_means_no_runs(self):
        assert whitespace_runs("abc") == []


class TestCollapsedRuns:
    def test_counts_only_runs_that_were_not_a_single_space(self):
        assert collapsed_runs("a b\tc  d\ne") == 3

    def test_single_spaces_cost_nothing(self):
        assert collapsed_runs("a b c d") == 0

    @given(TEXTY)
    def test_never_exceeds_the_total_run_count(self, text):
        assert 0 <= collapsed_runs(text) <= len(whitespace_runs(text))


class TestSplitError:
    def test_attributes_error_to_both_causes(self):
        # 100 chunks-worth reconstructed, 3 collapsed runs, oracle says 95 normalized
        # and 97 original: pairwise (97-95)=+2 over-count, whitespace (95+3-97)=+1.
        split = split_error(
            reconstructed_total=100,
            real_original=97,
            real_normalized=95,
            text="a\tb\tc\td",
        )
        assert isinstance(split, ErrorSplit)
        assert (split.collapsed_runs, split.pairwise, split.whitespace) == (3, 2, 1)
        assert split.total == 3
        assert split.pairwise + split.whitespace == split.total

    def test_a_perfect_reconstruction_attributes_nothing(self):
        split = split_error(
            reconstructed_total=98,
            real_original=98,
            real_normalized=95,
            text="a\tb\tc\td",
        )
        assert (split.total, split.pairwise, split.whitespace) == (0, 0, 0)

    def test_exposes_the_intermediate_values_for_the_record(self):
        split = split_error(reconstructed_total=100, real_original=97, real_normalized=95, text="a\tb")
        assert split.reconstructed_normalized == 99
        assert (split.real_original, split.real_normalized) == (97, 95)

    @given(
        recon=st.integers(0, 10_000),
        original=st.integers(0, 10_000),
        normalized=st.integers(0, 10_000),
        text=TEXTY,
    )
    def test_the_identity_holds_for_any_measurements(self, recon, original, normalized, text):
        split = split_error(
            reconstructed_total=recon,
            real_original=original,
            real_normalized=normalized,
            text=text,
        )
        assert split.pairwise + split.whitespace == split.total == recon - original


class TestCheckExtraTerm:
    def test_returns_the_run_count_when_the_parent_agrees(self):
        # "a\tb\tc" has two non-single-space runs, so reconstructing the original should
        # cost exactly two more than reconstructing the normalized form.
        assert check_extra_term(reconstructed_original=102, reconstructed_normalized=100, text="a\tb\tc") == 2

    def test_raises_when_the_parent_added_a_different_number(self):
        # This is the failure the split cannot otherwise see: the totals would still add
        # up, but blame would shift silently between the two causes.
        with pytest.raises(SplitMismatchError, match="no longer matches"):
            check_extra_term(reconstructed_original=105, reconstructed_normalized=100, text="a\tb\tc")

    def test_agrees_when_there_is_no_whitespace_to_collapse(self):
        assert check_extra_term(reconstructed_original=50, reconstructed_normalized=50, text="a b c") == 0
