"""Durable append-only cache of measured ``count_tokens`` values.

Every oracle answer is written to a JSONL file the moment it arrives, flushed and fsync'd,
so an interrupted run never loses measurements and a re-run costs nothing for anything
already measured. This is the same discipline the parent project used for its probe
campaign, and it is what makes the A -> B progression auditable: the cache file IS the
record of every distinct string ever measured.

The cache is keyed by the exact string sent to the oracle, so it is safe to share across
phases — a chunk measured during the 200-line sample is not re-measured for the full file.
"""

from __future__ import annotations

import json
import os
import threading
from typing import TYPE_CHECKING, Any

from .jsonshape import as_int, as_object

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable
    from pathlib import Path


def encode_entry(text: str, count: int) -> str:
    """One JSONL record: the exact measured string and its raw ``input_tokens``."""
    return json.dumps({"s": text, "n": count}, ensure_ascii=False)


def parse_entries(lines: Iterable[str]) -> dict[str, int]:
    """Rebuild the cache mapping from JSONL lines, tolerating a torn final line.

    A crash mid-write can leave a partial last line. That single record is dropped rather
    than failing the load: the string it names simply gets measured again.
    """
    table: dict[str, int] = {}
    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue
        try:
            parsed: Any = json.loads(stripped)
        except json.JSONDecodeError:
            continue
        record = as_object(parsed)
        if record is None:
            continue
        text = record.get("s")
        count = as_int(record.get("n"))
        if isinstance(text, str) and count is not None:
            table[text] = count
    return table


class CountCache:
    """Thread-safe memo over the oracle, persisted to an append-only JSONL file."""

    def __init__(self, path: Path, fetch: Callable[[str], int]) -> None:
        self._path = path
        self._fetch = fetch
        self._lock = threading.Lock()
        self._write_lock = threading.Lock()
        self._key_locks: dict[str, threading.Lock] = {}
        self._table: dict[str, int] = {}
        self.fetches = 0
        self.hits = 0
        self.load()

    def load(self) -> None:
        """Read any previously measured values off disk."""
        if not self._path.exists():
            return
        with self._path.open(encoding="utf-8") as handle:
            self._table.update(parse_entries(handle))

    def _append(self, text: str, count: int) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with self._write_lock, self._path.open("a", encoding="utf-8") as handle:
            handle.write(encode_entry(text, count) + "\n")
            handle.flush()
            os.fsync(handle.fileno())

    def peek(self, text: str) -> int | None:
        """Cached value for ``text``, or ``None`` if it has never been measured."""
        with self._lock:
            return self._table.get(text)

    def _key_lock(self, text: str) -> threading.Lock:
        """The lock guarding measurement of one specific string."""
        with self._lock:
            lock = self._key_locks.get(text)
            if lock is None:
                lock = threading.Lock()
                self._key_locks[text] = lock
            return lock

    def _hit(self) -> None:
        with self._lock:
            self.hits += 1

    def _measure_once(self, text: str) -> int:
        """Measure ``text`` unless another thread already did while we waited for its lock."""
        cached = self.peek(text)
        if cached is not None:
            self._hit()
            return cached
        count = self._fetch(text)
        self._append(text, count)
        with self._lock:
            self._table[text] = count
            self.fetches += 1
        return count

    def raw(self, text: str) -> int:
        """Cached-or-measured raw count. Matches the parent project's oracle interface.

        Measurement of a given string is serialized on a per-string lock. Without it, two
        threads that miss simultaneously would both call the oracle and both append to the
        cache file — burning rate limit and leaving duplicate records that make the file a
        misleading account of what was actually measured.
        """
        cached = self.peek(text)
        if cached is not None:
            self._hit()
            return cached
        with self._key_lock(text):
            return self._measure_once(text)

    @property
    def size(self) -> int:
        """Number of distinct strings measured so far."""
        with self._lock:
            return len(self._table)

    def missing(self, texts: Iterable[str]) -> list[str]:
        """The subset of ``texts`` not yet measured, de-duplicated, order preserved."""
        seen: set[str] = set()
        out: list[str] = []
        with self._lock:
            for text in texts:
                if text not in self._table and text not in seen:
                    seen.add(text)
                    out.append(text)
        return out
