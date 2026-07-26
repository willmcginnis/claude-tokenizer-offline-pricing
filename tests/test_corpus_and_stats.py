from __future__ import annotations

import hashlib
from dataclasses import dataclass

from mdtokval import corpus, stats

TEXT = "alpha\n\nbeta gamma\n   \ndelta\n"


class TestSplitting:
    def test_numbers_lines_from_one_and_drops_the_newline(self):
        lines = corpus.split_lines("a\nb")
        assert [(line.number, line.text) for line in lines] == [(1, "a"), (2, "b")]

    def test_trailing_newline_yields_a_final_empty_line(self):
        assert corpus.split_lines("a\n")[-1].text == ""

    def test_countable_drops_blank_and_whitespace_only_lines(self):
        kept = corpus.countable(corpus.split_lines(TEXT))
        assert [line.number for line in kept] == [1, 3, 5]


class TestSampling:
    def test_is_reproducible_for_a_fixed_seed(self):
        lines = corpus.split_lines("\n".join(f"line{i}" for i in range(500)))
        assert corpus.sample(lines, 40, 7) == corpus.sample(lines, 40, 7)

    def test_different_seeds_pick_different_lines(self):
        lines = corpus.split_lines("\n".join(f"line{i}" for i in range(500)))
        assert corpus.sample(lines, 40, 7) != corpus.sample(lines, 40, 8)

    def test_returns_lines_in_file_order(self):
        lines = corpus.split_lines("\n".join(f"line{i}" for i in range(500)))
        picked = corpus.sample(lines, 40, 7)
        assert [line.number for line in picked] == sorted(line.number for line in picked)

    def test_returns_everything_when_the_sample_meets_the_population(self):
        lines = corpus.split_lines("a\nb\nc")
        assert corpus.sample(lines, 3, 1) == lines
        assert corpus.sample(lines, 99, 1) == lines

    def test_samples_without_replacement(self):
        lines = corpus.split_lines("\n".join(f"line{i}" for i in range(80)))
        picked = corpus.sample(lines, 50, 3)
        assert len({line.number for line in picked}) == 50


class TestHeldOut:
    def test_excludes_the_evaluation_lines_by_number(self):
        lines = corpus.split_lines("a\nb\nc\nd")
        rest = corpus.held_out(lines, [lines[1], lines[3]])
        assert [line.number for line in rest] == [1, 3]

    def test_returns_everything_when_nothing_is_excluded(self):
        lines = corpus.split_lines("a\nb")
        assert corpus.held_out(lines, []) == lines


def outcome(number: int, real: int, recon: int, text: str = "x") -> stats.LineOutcome:
    return stats.LineOutcome(number=number, text=text, real=real, reconstructed=recon)


class TestLineOutcome:
    def test_delta_is_signed_reconstruction_error(self):
        assert outcome(1, 10, 12).delta == 2
        assert outcome(1, 10, 9).delta == -1

    def test_exact_means_zero_delta(self):
        assert outcome(1, 10, 10).exact
        assert not outcome(1, 10, 11).exact


class TestSummarize:
    def test_counts_exact_hits_and_totals_tokens(self):
        agreement = stats.summarize([outcome(1, 10, 10), outcome(2, 20, 21), outcome(3, 5, 5)])
        assert (agreement.total, agreement.exact) == (3, 2)
        assert agreement.rate == 2 / 3
        assert (agreement.real_tokens, agreement.reconstructed_tokens) == (35, 36)
        assert agreement.token_error == 1

    def test_delta_histogram_is_sorted_by_delta(self):
        agreement = stats.summarize([outcome(1, 10, 12), outcome(2, 10, 9), outcome(3, 10, 12)])
        assert agreement.delta_histogram == ((-1, 1), (2, 2))

    def test_empty_input_has_a_zero_rate_rather_than_dividing_by_zero(self):
        agreement = stats.summarize([])
        assert (agreement.total, agreement.rate, agreement.token_error) == (0, 0.0, 0)


class TestMisses:
    def test_returns_only_non_exact_outcomes(self):
        bad = stats.misses([outcome(1, 10, 10), outcome(2, 10, 11)])
        assert [m.number for m in bad] == [2]

    def test_orders_by_worst_absolute_error_then_line_number(self):
        bad = stats.misses([outcome(5, 10, 11), outcome(2, 10, 4), outcome(9, 10, 9), outcome(1, 10, 11)])
        assert [m.number for m in bad] == [2, 1, 5, 9]

    def test_empty_when_everything_matched(self):
        assert stats.misses([outcome(1, 10, 10)]) == []


@dataclass(frozen=True)
class FakeInterval:
    low: float
    high: float


class TestConfidence:
    def test_delegates_to_the_injected_wilson_implementation(self):
        seen: list[tuple[int, int]] = []

        def wilson(hits, total):
            seen.append((hits, total))
            return FakeInterval(0.9, 0.99)

        agreement = stats.summarize([outcome(1, 1, 1), outcome(2, 1, 2)])
        assert stats.confidence(agreement, wilson) == (0.9, 0.99)
        assert seen == [(1, 2)]

    def test_returns_none_for_an_empty_sample(self):
        assert stats.confidence(stats.summarize([]), lambda h, n: FakeInterval(0.0, 1.0)) is None

    def test_returns_none_when_the_interval_lacks_float_bounds(self):
        agreement = stats.summarize([outcome(1, 1, 1)])
        assert stats.confidence(agreement, lambda h, n: object()) is None


class TestFingerprint:
    def test_identifies_the_exact_bytes(self):
        fp = corpus.fingerprint("abc")
        assert fp["bytes"] == 3
        assert fp["chars"] == 3
        assert fp["sha256"] == hashlib.sha256(b"abc").hexdigest()

    def test_distinguishes_revisions_that_differ_by_one_character(self):
        # The whole point: ~/dev/CLAUDE.md was edited mid-project, so a count without a
        # hash of the bytes it came from is not reproducible.
        assert corpus.fingerprint("abc")["sha256"] != corpus.fingerprint("abd")["sha256"]

    def test_counts_bytes_and_chars_separately_for_multibyte_text(self):
        fp = corpus.fingerprint("café")
        assert (fp["chars"], fp["bytes"]) == (4, 5)

    def test_counts_lines_the_same_way_split_lines_does(self):
        text = "a\nb\nc\n"
        assert corpus.fingerprint(text)["lines"] == len(corpus.split_lines(text))
