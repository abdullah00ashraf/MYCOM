"""Track 0 automated schema parity tests against contracts/duplex_protocol_v2.json."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from services.agent_core.contracts.protocol_v2 import (
    parse_client_envelope,
    parse_server_envelope,
)

CONTRACT_PATH = Path(__file__).resolve().parents[2] / "contracts" / "duplex_protocol_v2.json"


def test_all_contract_examples_validate_in_pydantic() -> None:
    contract = json.loads(CONTRACT_PATH.read_text(encoding="utf-8"))
    server_examples = contract["server_examples"]
    client_examples = contract["client_examples"]

    parsed_server_types = []
    for item in server_examples:
        parsed = parse_server_envelope(item)
        parsed_server_types.append(parsed.event_type)
        assert parsed.model_dump() is not None

    assert set(parsed_server_types) == set(contract["server_envelopes"])

    parsed_client_types = []
    for item in client_examples:
        parsed = parse_client_envelope(item)
        parsed_client_types.append(parsed.type)
        assert parsed.model_dump() is not None

    assert set(parsed_client_types) == set(contract["client_envelopes"])


def test_contract_rejects_extra_fields_and_invalid_states() -> None:
    with pytest.raises(ValidationError):
        parse_server_envelope(
            {
                "event_type": "bot.state_changed",
                "state": "UNKNOWN_STATE",
                "reason": "test",
                "turn_id": "t1",
                "timestamp_ms": 100,
                "audio_rms": 0.1,
            }
        )

    with pytest.raises(ValidationError):
        parse_client_envelope(
            {
                "type": "control.call_lifecycle",
                "action": "start_call",
                "unexpected_field": 123,
            }
        )
