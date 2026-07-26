"""Concurrent pre-measurement of the strings a phase will need.

The parent's ``reconstructed_count`` asks its oracle for one string at a time. At ~150 ms a
round trip, the roughly 5,700 distinct chunks in the corpus would take a quarter of an hour
of pure waiting. Since the spy pass tells us the full set up front, we measure it
concurrently across every credential slot first; the reconstruction then runs from cache.

Concurrency is bounded per slot rather than globally: the rate limit is a per-account
bucket, so the sensible fan-out scales with how many slots are live.
"""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Sequence

    from .store import CountCache

# Empirically the parent project sustained ~20 in-flight requests per account without the
# rate limiter becoming the bottleneck.
REQUESTS_PER_SLOT = 12

ProgressFn = Callable[[int, int], None]


def worker_count(slots: int, requests_per_slot: int = REQUESTS_PER_SLOT) -> int:
    """How many requests to keep in flight for a given number of live slots."""
    return max(1, slots) * requests_per_slot


def prime(
    cache: CountCache,
    texts: Sequence[str],
    *,
    workers: int,
    progress: ProgressFn | None = None,
    progress_every: int = 250,
) -> int:
    """Measure every not-yet-cached string in ``texts``. Returns how many were fetched.

    Exceptions propagate: a phase that silently dropped measurements would report an
    agreement rate computed from a partial corpus, which is worse than failing.
    """
    pending = cache.missing(texts)
    if not pending:
        return 0
    done = 0
    with ThreadPoolExecutor(max_workers=workers) as executor:
        for _ in executor.map(cache.raw, pending):
            done += 1
            if progress is not None and (done % progress_every == 0 or done == len(pending)):
                progress(done, len(pending))
    return len(pending)
