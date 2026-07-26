from __future__ import annotations

import json

import pytest

from mdtokval.creds import (
    CredentialError,
    Slot,
    parse_expiry_epoch,
    parse_slots,
    parse_token,
    redact,
)


def blob(token: str = "tok-abc", expires_ms: object = 1_700_000_000_000) -> str:
    payload: dict[str, object] = {"claudeAiOauth": {"accessToken": token}}
    oauth = payload["claudeAiOauth"]
    assert isinstance(oauth, dict)
    if expires_ms is not None:
        oauth["expiresAt"] = expires_ms
    return json.dumps(payload)


class TestParseSlots:
    def test_keeps_enabled_slots_in_config_order(self):
        config = {
            "accounts": [
                {"label": "A", "keychain_service": "svc-a"},
                {"label": "B", "keychain_service": "svc-b", "enabled": True},
            ]
        }
        assert parse_slots(config) == [Slot("A", "svc-a"), Slot("B", "svc-b")]

    def test_skips_disabled_entries(self):
        config = {
            "accounts": [
                {"label": "A", "keychain_service": "svc-a"},
                {"label": "B", "keychain_service": "svc-b", "enabled": False},
            ]
        }
        assert [s.label for s in parse_slots(config)] == ["A"]

    def test_skips_entries_without_a_service_or_label(self):
        config = {
            "accounts": [
                {"label": "A", "keychain_service": "svc-a"},
                {"label": "no-service"},
                {"keychain_service": "svc-orphan"},
                {"label": 7, "keychain_service": "svc-c"},
                "not-a-dict",
            ]
        }
        assert [s.label for s in parse_slots(config)] == ["A"]

    def test_deduplicates_slots_sharing_one_keychain_service(self):
        # Two config dirs can point at the same underlying login; measuring through both
        # would not add rate-limit headroom, and would skew per-slot accounting.
        config = {
            "accounts": [
                {"label": "A", "keychain_service": "svc-shared"},
                {"label": "A-alias", "keychain_service": "svc-shared"},
            ]
        }
        assert [s.label for s in parse_slots(config)] == ["A"]

    @pytest.mark.parametrize(
        "config",
        [
            ["not", "a", "dict"],
            {"no_accounts_key": []},
            {"accounts": "not-a-list"},
            {"accounts": []},
            {"accounts": [{"label": "A", "keychain_service": "s", "enabled": False}]},
        ],
    )
    def test_rejects_unusable_configs(self, config):
        with pytest.raises(CredentialError):
            parse_slots(config)


class TestParseToken:
    def test_extracts_the_access_token(self):
        assert parse_token(blob("tok-xyz")) == "tok-xyz"

    @pytest.mark.parametrize(
        "raw",
        [
            "{not json",
            '["a list"]',
            "{}",
            '{"claudeAiOauth": "not-an-object"}',
            '{"claudeAiOauth": {}}',
            '{"claudeAiOauth": {"accessToken": ""}}',
            '{"claudeAiOauth": {"accessToken": 42}}',
        ],
    )
    def test_rejects_malformed_blobs(self, raw):
        with pytest.raises(CredentialError):
            parse_token(raw)

    def test_error_message_never_carries_the_blob(self):
        # A credential blob in an exception string ends up in logs and tracebacks.
        secret = "sk-ant-oat-do-not-leak"
        with pytest.raises(CredentialError) as caught:
            parse_token(json.dumps({"claudeAiOauth": {"refreshToken": secret}}))
        assert secret not in str(caught.value)


class TestParseExpiry:
    def test_converts_milliseconds_to_seconds(self):
        assert parse_expiry_epoch(blob(expires_ms=1_700_000_000_000)) == 1_700_000_000.0

    @pytest.mark.parametrize("value", [None, "soon", True])
    def test_returns_none_when_absent_or_not_a_number(self, value):
        assert parse_expiry_epoch(blob(expires_ms=value)) is None

    def test_returns_none_when_the_payload_is_not_an_object(self):
        assert parse_expiry_epoch('"just a string"') is None

    def test_returns_none_when_oauth_section_is_not_an_object(self):
        assert parse_expiry_epoch('{"claudeAiOauth": 3}') is None


def test_redact_lists_labels_and_services_only():
    assert redact([Slot("A", "svc-a"), Slot("B", "svc-b")]) == ["A(svc-a)", "B(svc-b)"]
