"""Learn what a reconstruction will ask the oracle, without asking the oracle.

The parent's ``reconstructed_count`` decides which strings it needs purely from the text's
shape — the counts it gets back never steer control flow. So running it against a stand-in
oracle that records requests and returns a constant reveals the exact set of strings a real
run would measure, at zero network cost.

Two things fall out of that:

* **Pre-warming.** Collect the strings for a whole phase, fetch them concurrently across
  every credential slot, and the real reconstruction then runs entirely from cache. Serial
  fetching inside ``reconstructed_count`` would be one round trip at a time.
* **Chunk recovery without a fork.** Given a boundary-type map that already covers every
  possible type, ``reconstructed_count`` never takes its measure-a-new-type branch, so the
  recorded request list *is* its chunk sequence, in order. That gives us the pretokenized
  chunks for calibration straight from the parent's own code path, with no risk of a
  reimplementation drifting from it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from .parent import ReconstructFn

# Any value works: reconstruction arithmetic never branches on a count.
STUB_COUNT = 7


class RecordingOracle:
    """Stands in for the parent's ``CachedOracle``, recording every string requested."""

    def __init__(self, stub: int = STUB_COUNT) -> None:
        self.requested: list[str] = []
        self._stub = stub

    def raw(self, text: str) -> int:
        """Record the request and hand back the stub count."""
        self.requested.append(text)
        return self._stub


def required_strings(
    reconstruct: ReconstructFn,
    text: str,
    kmap: Mapping[str, int],
) -> list[str]:
    """Every string ``reconstruct(text, ...)`` would measure, in request order.

    With a saturated ``kmap`` this is exactly the chunk sequence; with a partial one it also
    includes the concatenations needed to measure each unseen boundary type.
    """
    oracle = RecordingOracle()
    reconstruct(text=text, oracle=oracle, kmap=kmap)
    return oracle.requested


def distinct(strings: Sequence[str]) -> list[str]:
    """De-duplicate while preserving first-seen order."""
    seen: set[str] = set()
    out: list[str] = []
    for item in strings:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out
