from __future__ import annotations

import json

import pytest

from mdtokval.creds import CredentialError, Slot
from mdtokval.pool import OracleHttpError, OraclePool, OracleUnavailableError, RetryPolicy

SLOTS = [Slot("A", "svc-a"), Slot("B", "svc-b"), Slot("C", "svc-c")]


def blob(token: str) -> str:
    return json.dumps({"claudeAiOauth": {"accessToken": token}})


class Recorder:
    """Scripted stand-in for the HTTPS call, recording (token, text) per attempt."""

    def __init__(self, script):
        self.script = list(script)
        self.calls: list[tuple[str, str]] = []

    def __call__(self, token: str, text: str) -> int:
        self.calls.append((token, text))
        outcome = self.script.pop(0) if self.script else 11
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def make_pool(script, *, slots=SLOTS, reader=None, **policy_kwargs):
    sleeps: list[float] = []
    pool = OraclePool(
        slots,
        read_blob=reader or (lambda slot: blob(f"tok-{slot.label}")),
        http_count=Recorder(script),
        sleep=sleeps.append,
        policy=RetryPolicy(**policy_kwargs),
    )
    return pool, sleeps


class TestConstruction:
    def test_requires_at_least_one_slot(self):
        with pytest.raises(OracleUnavailableError):
            OraclePool([])

    def test_starts_with_every_slot_live(self):
        pool, _ = make_pool([])
        assert pool.live_labels == ["A", "B", "C"]


class TestHappyPath:
    def test_returns_the_count_and_records_the_slot(self):
        pool, _ = make_pool([42])
        assert pool.count("hello") == 42
        assert pool.stats.calls == 1
        assert pool.stats.per_slot == {"A": 1}

    def test_rotates_across_slots_on_successive_calls(self):
        pool, _ = make_pool([1, 2, 3, 4])
        for _ in range(4):
            pool.count("x")
        assert pool.stats.per_slot == {"A": 2, "B": 1, "C": 1}

    def test_reuses_a_cached_token_rather_than_rereading_the_keychain(self):
        reads: list[str] = []

        def reader(slot):
            reads.append(slot.label)
            return blob(f"tok-{slot.label}")

        pool, _ = make_pool([1, 2, 3, 4], slots=[SLOTS[0]], reader=reader)
        for _ in range(4):
            pool.count("x")
        assert reads == ["A"]


class TestRateLimits:
    def test_hops_to_the_next_slot_on_429(self):
        pool, _ = make_pool([OracleHttpError(429), 5])
        assert pool.count("x") == 5
        assert pool.stats.retries_429 == 1
        assert pool.stats.per_slot == {"B": 1}

    def test_sleeps_only_after_a_full_lap_of_rate_limited_slots(self):
        pool, sleeps = make_pool([OracleHttpError(429)] * 3 + [7], rate_limit_pause=0.25)
        assert pool.count("x") == 7
        assert sleeps == [0.25]

    def test_does_not_retire_a_rate_limited_slot(self):
        pool, _ = make_pool([OracleHttpError(429), 5])
        pool.count("x")
        assert pool.live_labels == ["A", "B", "C"]


class TestAuthFailures:
    def test_refreshes_the_token_once_and_retries_the_same_slot(self):
        tokens = iter(["stale", "fresh"])
        pool, _ = make_pool(
            [OracleHttpError(401), 9],
            slots=[SLOTS[0]],
            reader=lambda _slot: blob(next(tokens)),
        )
        assert pool.count("x") == 9
        assert pool.stats.retries_auth == 1
        http = pool._http_count
        assert isinstance(http, Recorder)
        assert [token for token, _ in http.calls] == ["stale", "fresh"]

    def test_retires_the_slot_when_the_refreshed_token_also_fails(self):
        pool, _ = make_pool([OracleHttpError(403), OracleHttpError(403), 4])
        assert pool.count("x") == 4
        assert "A" in pool.stats.retired_slots
        assert pool.live_labels == ["B", "C"]

    def test_retires_the_slot_when_the_keychain_read_fails_on_refresh(self):
        seen: list[str] = []

        def reader(slot):
            # Only slot A's item disappears mid-run; B and C stay readable.
            if slot.label == "A" and "A" in seen:
                raise CredentialError("keychain gone")
            seen.append(slot.label)
            return blob(f"tok-{slot.label}")

        pool, _ = make_pool([OracleHttpError(401), 4], reader=reader)
        assert pool.count("x") == 4
        assert pool.stats.retired_slots == ["A"]
        # Removing A shifts the rotation cursor's modulo, so the retry lands on C rather
        # than B. Which live slot serves the retry does not matter; that one does is what
        # the pool promises.
        assert pool.stats.per_slot == {"C": 1}

    def test_retiring_a_slot_twice_records_it_once(self):
        # Two threads can fail on the same slot concurrently; the second retire must not
        # blow up on a list.remove of an already-removed element.
        pool, _ = make_pool([])
        pool._retire(SLOTS[0])
        pool._retire(SLOTS[0])
        assert pool.stats.retired_slots == ["A"]
        assert pool.live_labels == ["B", "C"]

    def test_retires_a_slot_whose_credential_cannot_be_read_at_all(self):
        def reader(slot):
            if slot.label == "A":
                raise CredentialError("no such keychain item")
            return blob(f"tok-{slot.label}")

        pool, _ = make_pool([6], reader=reader)
        assert pool.count("x") == 6
        assert pool.stats.retired_slots == ["A"]
        assert pool.live_labels == ["B", "C"]


class TestTransientAndFatalErrors:
    @pytest.mark.parametrize("status", [0, 500, 503])
    def test_retries_transient_failures_after_a_pause(self, status):
        pool, sleeps = make_pool([OracleHttpError(status), 8], network_pause=2.0)
        assert pool.count("x") == 8
        assert pool.stats.retries_network == 1
        assert sleeps == [2.0]

    def test_gives_up_once_transient_failures_exceed_the_budget(self):
        pool, _ = make_pool([OracleHttpError(0)] * 6, max_network_retries=3)
        with pytest.raises(OracleUnavailableError, match="network kept failing"):
            pool.count("x")

    def test_raises_immediately_on_a_deterministic_client_error(self):
        # A 400 (e.g. empty message content) will fail identically forever; retrying it
        # would burn the rate limit to learn nothing.
        pool, _ = make_pool([OracleHttpError(400, "content must be non-empty")])
        with pytest.raises(OracleHttpError) as caught:
            pool.count("")
        assert caught.value.status == 400

    def test_error_text_includes_detail_when_present(self):
        assert "why" in str(OracleHttpError(400, "why"))
        assert str(OracleHttpError(429)).endswith("429")


class TestExhaustion:
    def test_raises_once_every_slot_is_retired(self):
        def reader(_slot):
            raise CredentialError("all gone")

        pool, _ = make_pool([], reader=reader)
        with pytest.raises(OracleUnavailableError, match="retired"):
            pool.count("x")

    def test_raises_when_rotation_runs_out_without_success(self):
        pool, _ = make_pool([OracleHttpError(429)] * 50, slots=[SLOTS[0]], max_rounds=3)
        with pytest.raises(OracleUnavailableError, match="exhausted rotation"):
            pool.count("x")
