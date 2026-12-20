"""Pre-synthesized Opener & Pivot Audio Bank with exact pred_dur word alignments."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
import hashlib
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import structlog

from services.agent_core.schemas import SpeculativeToken

if TYPE_CHECKING:
    from services.agent_core.bot.persona import PersonaRegistry
    from services.agent_core.synthesis.kokoro_engine import KokoroEngine

logger = structlog.get_logger(__name__)

BARGE_IN_PIVOTS: dict[str, str] = {
    "pivot_got_it": "Got it —",
    "pivot_switching": "Sure, switching now —",
    "pivot_understood": "Understood —",
}

THINKING_CUES: dict[str, str] = {
    "cue_checking": "Let me check that.",
    "cue_one_sec": "One second.",
}

CONFIRMATION_NOTICE_PREFIX = ("confirm_prefix", "Confirmation needed on your screen.")


@dataclass(frozen=True)
class CachedAudioClip:
    """Self-contained pre-synthesized clip preserving exact pred_dur word timestamps."""

    key: str
    text: str
    voice_id: str
    sample_rate_hz: int
    pcm_s16le: bytes
    word_alignments: tuple[SpeculativeToken, ...]
    duration_ms: float
    voice_hash: str
    backend_name: str

    def retime_alignments(self, offset_ms: float, start_word_idx: int) -> list[SpeculativeToken]:
        """Shifts word alignments to splice seamlessly onto any turn timeline offset."""
        return [
            SpeculativeToken(
                idx=start_word_idx + i,
                word=tok.word,
                start_ms=round(offset_ms + tok.start_ms, 2),
                end_ms=round(max(offset_ms + tok.start_ms + 1.0, offset_ms + tok.end_ms), 2),
                committed=False,
            )
            for i, tok in enumerate(self.word_alignments)
        ]


class OpenerAudioCache:
    """Non-blocking pre-warmed audio cache for greetings, pivots, cues, and notices."""

    def __init__(self) -> None:
        self._clips: dict[tuple[str, str], CachedAudioClip] = {}
        self._warm_lock = asyncio.Lock()
        self._warm_task: asyncio.Task[int] | None = None
        self._warmed_count = 0

    @property
    def size(self) -> int:
        return len(self._clips)

    @property
    def warmed_count(self) -> int:
        return self._warmed_count

    def get(self, key: str, voice_id: str) -> CachedAudioClip | None:
        return self._clips.get((key, voice_id))

    def start_background_warmup(
        self,
        tts: KokoroEngine,
        personas: PersonaRegistry,
    ) -> asyncio.Task[int]:
        if self._warm_task is not None and not self._warm_task.done():
            return self._warm_task
        self._warm_task = asyncio.create_task(
            self.warm_all(tts, personas),
            name="opener-cache-warmup",
        )
        return self._warm_task

    async def cancel_warmup(self) -> None:
        if self._warm_task is not None and not self._warm_task.done():
            self._warm_task.cancel()
            try:
                await self._warm_task
            except asyncio.CancelledError:
                pass
            self._warm_task = None

    async def warm_all(
        self,
        tts: KokoroEngine,
        personas: PersonaRegistry,
    ) -> int:
        """Pre-synthesizes greetings, pivots, cues, and confirmation notices per voice."""
        async with self._warm_lock:
            entries: list[tuple[str, str, str]] = []
            listed = personas.list_personas()
            # Warm default persona first (aria_ops) for fastest live availability
            ordered = sorted(listed, key=lambda p: 0 if p.persona_id == "aria_ops" else 1)

            for persona in ordered:
                entries.append((f"greeting_{persona.persona_id}", persona.greeting_text, persona.voice_id))
                entries.append((f"cue_{persona.persona_id}", persona.thinking_cue_text, persona.voice_id))

            seen_voices: set[str] = set()
            for persona in ordered:
                vid = persona.voice_id
                if vid in seen_voices:
                    continue
                seen_voices.add(vid)
                for pkey, ptext in BARGE_IN_PIVOTS.items():
                    entries.append((pkey, ptext, vid))
                for ckey, ctext in THINKING_CUES.items():
                    entries.append((ckey, ctext, vid))
                entries.append((CONFIRMATION_NOTICE_PREFIX[0], CONFIRMATION_NOTICE_PREFIX[1], vid))

            newly_cached = 0
            for key, text, voice_id in entries:
                if (key, voice_id) in self._clips:
                    continue
                clip = await self._synthesize_clip(tts, key=key, text=text, voice_id=voice_id)
                if clip is not None:
                    self._clips[(key, voice_id)] = clip
                    newly_cached += 1

            self._warmed_count = len(self._clips)
            logger.info(
                "opener_cache_warmed",
                clips=self._warmed_count,
                newly_cached=newly_cached,
                backend=tts.backend_name,
            )
            return self._warmed_count

    async def warm_single(
        self,
        tts: KokoroEngine,
        key: str,
        text: str,
        voice_id: str,
    ) -> CachedAudioClip | None:
        existing = self.get(key, voice_id)
        if existing is not None and existing.text == text:
            return existing
        clip = await self._synthesize_clip(tts, key=key, text=text, voice_id=voice_id)
        if clip is not None:
            self._clips[(key, voice_id)] = clip
            self._warmed_count = len(self._clips)
        return clip

    @staticmethod
    async def _synthesize_clip(
        tts: KokoroEngine,
        key: str,
        text: str,
        voice_id: str,
    ) -> CachedAudioClip | None:
        pcm_bytes, alignments, duration_ms, _ = await tts.synthesize_single_clause(
            text=text,
            voice=voice_id,
            start_word_idx=0,
            start_offset_ms=0.0,
        )
        if not pcm_bytes or not alignments:
            return None
        samples = np.frombuffer(pcm_bytes, dtype=np.int16)
        if samples.size == 0 or int(np.max(np.abs(samples))) == 0:
            return None

        digest = hashlib.sha256(
            f"{voice_id}:{tts.sample_rate_hz}:{len(pcm_bytes)}:{tts.backend_name}".encode("utf-8")
        ).hexdigest()[:16]
        return CachedAudioClip(
            key=key,
            text=text,
            voice_id=voice_id,
            sample_rate_hz=tts.sample_rate_hz,
            pcm_s16le=pcm_bytes,
            word_alignments=tuple(alignments),
            duration_ms=round(duration_ms, 2),
            voice_hash=digest,
            backend_name=tts.backend_name,
        )
