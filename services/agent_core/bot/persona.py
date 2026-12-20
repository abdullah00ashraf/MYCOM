"""Persona registry and conversational sensitivity mapping for MYCOM v2."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

from services.agent_core.contracts.protocol_v2 import BotVerbosity, InterruptionSensitivity

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_PERSONAS_PATH = PROJECT_ROOT / "config" / "bot_personas.yaml"


@dataclass(frozen=True)
class BotPersona:
    persona_id: str
    display_name: str
    voice_id: str
    verbosity: BotVerbosity
    interruption_sensitivity: InterruptionSensitivity
    greeting_text: str
    thinking_cue_text: str
    silence_checkin_text: str
    wrap_up_text: str
    system_style_directive: str


def sensitivity_to_barge_threshold(sensitivity: InterruptionSensitivity) -> float:
    mapping: dict[InterruptionSensitivity, float] = {
        "low": 0.78,
        "medium": 0.72,
        "high": 0.64,
    }
    return mapping[sensitivity]


class PersonaRegistry:
    """In-memory catalog of selectable calling bot personas."""

    def __init__(self, default_id: str, personas: dict[str, BotPersona]) -> None:
        self.default_id = default_id
        self._personas = dict(personas)

    def get(self, persona_id: str | None = None) -> BotPersona:
        if persona_id and persona_id in self._personas:
            return self._personas[persona_id]
        return self._personas[self.default_id]

    def list_personas(self) -> list[BotPersona]:
        return list(self._personas.values())


def load_persona_registry(path: Path | None = None) -> PersonaRegistry:
    resolved = path or DEFAULT_PERSONAS_PATH
    if resolved.exists():
        raw = yaml.safe_load(resolved.read_text(encoding="utf-8")) or {}
    else:
        raw = {}

    default_id = str(raw.get("default_persona", "aria_ops"))
    personas_raw = raw.get("personas", {})
    parsed: dict[str, BotPersona] = {}

    for pid, entry in personas_raw.items():
        if not isinstance(entry, dict):
            continue
        parsed[pid] = BotPersona(
            persona_id=str(entry.get("persona_id", pid)),
            display_name=str(entry.get("display_name", pid)),
            voice_id=str(entry.get("voice_id", "af_heart")),
            verbosity=entry.get("verbosity", "concise"),
            interruption_sensitivity=entry.get("interruption_sensitivity", "medium"),
            greeting_text=str(entry.get("greeting_text", "Hey, I'm live and listening.")),
            thinking_cue_text=str(entry.get("thinking_cue_text", "Let me check that.")),
            silence_checkin_text=str(entry.get("silence_checkin_text", "Still there?")),
            wrap_up_text=str(entry.get("wrap_up_text", "Just jump back in whenever you're ready.")),
            system_style_directive=str(entry.get("system_style_directive", "")).strip(),
        )

    if "aria_ops" not in parsed:
        parsed["aria_ops"] = BotPersona(
            persona_id="aria_ops",
            display_name="Aria (Ops)",
            voice_id="af_heart",
            verbosity="concise",
            interruption_sensitivity="medium",
            greeting_text="Hey, I'm live and listening—what are we tackling?",
            thinking_cue_text="Let me check that.",
            silence_checkin_text="Still there? Want me to continue with {pending_topic}?",
            wrap_up_text="Whenever you're ready, just jump back in or end the call.",
            system_style_directive="Keep answers short, natural, and free of markdown or raw JSON.",
        )

    if default_id not in parsed:
        default_id = next(iter(parsed))
    return PersonaRegistry(default_id=default_id, personas=parsed)
