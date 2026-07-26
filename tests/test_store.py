from __future__ import annotations

import json
import threading

import pytest

from mdtokval.store import CountCache, encode_entry, parse_entries


class TestEncoding:
    def test_round_trips_through_the_jsonl_form(self):
        assert parse_entries([encode_entry(" hello", 8)]) == {" hello": 8}

    def test_preserves_strings_that_json_would_otherwise_mangle(self):
        # Chunks routinely carry leading spaces, quotes, backslashes and non-ASCII;
        # a cache that normalized any of those would key on the wrong string.
        awkward = ' "quoted"\\ — café\ttab'
        assert parse_entries([encode_entry(awkward, 3)]) == {awkward: 3}

    def test_keeps_the_leading_space_distinct_from_the_bare_word(self):
        table = parse_entries([encode_entry(" the", 7), encode_entry("the", 7)])
        assert set(table) == {" the", "the"}

    def test_non_ascii_is_written_unescaped_for_greppability(self):
        assert "café" in encode_entry("café", 8)


class TestParsingResilience:
    def test_skips_blank_lines(self):
        assert parse_entries(["", "  ", encode_entry("a", 7)]) == {"a": 7}

    def test_drops_a_torn_final_line_instead_of_failing(self):
        # A crash mid-fsync leaves a partial record; that string is simply re-measured.
        lines = [encode_entry("a", 7), '{"s": "b", "n": 8']
        assert parse_entries(lines) == {"a": 7}

    def test_ignores_records_of_the_wrong_shape(self):
        lines = [
            json.dumps([1, 2]),
            json.dumps({"s": "a"}),
            json.dumps({"n": 4}),
            json.dumps({"s": 5, "n": 4}),
            json.dumps({"s": "b", "n": "four"}),
            json.dumps({"s": "c", "n": True}),
            encode_entry("d", 9),
        ]
        assert parse_entries(lines) == {"d": 9}

    def test_last_record_wins_for_a_repeated_string(self):
        assert parse_entries([encode_entry("a", 7), encode_entry("a", 8)]) == {"a": 8}


class TestCountCache:
    def test_measures_once_then_serves_from_memory(self, tmp_path):
        calls: list[str] = []
        cache = CountCache(tmp_path / "c.jsonl", lambda s: (calls.append(s), 12)[1])
        assert cache.raw("hi") == 12
        assert cache.raw("hi") == 12
        assert calls == ["hi"]
        assert (cache.fetches, cache.hits, cache.size) == (1, 1, 1)

    def test_survives_a_restart_without_re_measuring(self, tmp_path):
        path = tmp_path / "c.jsonl"
        CountCache(path, lambda _s: 12).raw("hi")
        reopened = CountCache(path, lambda _s: (_ for _ in ()).throw(AssertionError("refetched")))
        assert reopened.raw("hi") == 12
        assert reopened.fetches == 0

    def test_starts_empty_when_no_cache_file_exists(self, tmp_path):
        assert CountCache(tmp_path / "absent.jsonl", lambda _s: 1).size == 0

    def test_creates_missing_parent_directories_on_first_write(self, tmp_path):
        cache = CountCache(tmp_path / "nested" / "deep" / "c.jsonl", lambda _s: 5)
        cache.raw("hi")
        assert (tmp_path / "nested" / "deep" / "c.jsonl").exists()

    def test_peek_reports_absence_without_measuring(self, tmp_path):
        cache = CountCache(tmp_path / "c.jsonl", lambda _s: 5)
        assert cache.peek("nope") is None
        assert cache.fetches == 0

    def test_missing_returns_uncached_strings_deduplicated_in_order(self, tmp_path):
        cache = CountCache(tmp_path / "c.jsonl", lambda _s: 5)
        cache.raw("known")
        assert cache.missing(["b", "known", "a", "b"]) == ["b", "a"]

    def test_reuses_one_lock_per_distinct_string(self, tmp_path):
        cache = CountCache(tmp_path / "c.jsonl", len)
        assert cache._key_lock("a") is cache._key_lock("a")
        assert cache._key_lock("a") is not cache._key_lock("b")

    def test_does_not_remeasure_when_another_thread_won_the_race(self, tmp_path):
        # The double-check inside the per-string lock: by the time this thread acquires
        # the lock, the value may already be there.
        cache = CountCache(tmp_path / "c.jsonl", lambda _s: pytest.fail("should not refetch"))
        cache._table["a"] = 41
        assert cache._measure_once("a") == 41
        assert (cache.fetches, cache.hits) == (0, 1)

    def test_is_safe_under_concurrent_readers(self, tmp_path):
        cache = CountCache(tmp_path / "c.jsonl", lambda s: len(s))
        words = [f"w{i}" for i in range(60)]
        errors: list[BaseException] = []

        def hammer():
            try:
                for w in words:
                    assert cache.raw(w) == len(w)
            except BaseException as exc:  # noqa: BLE001  # reason: worker threads must capture any failure for the main thread to assert on
                errors.append(exc)

        threads = [threading.Thread(target=hammer) for _ in range(6)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert not errors
        assert cache.size == len(words)
        # Every distinct string appears on disk exactly once despite six racing readers.
        written = (tmp_path / "c.jsonl").read_text().strip().splitlines()
        assert len(written) == len(words)
