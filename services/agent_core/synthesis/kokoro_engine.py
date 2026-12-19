"""Kokoro-82M streaming TTS with phoneme/token-duration and acoustic energy alignment."""

from __future__ import annotations

import asyncio
import importlib.util
from collections.abc import AsyncIterator
from pathlib import Path
import re
import time

import numpy as np
import structlog

from services.agent_core.schemas import SpeculativeToken
from services.agent_core.synthesis.base_tts import BaseStreamingTTS, SynthesizedChunk

logger = structlog.get_logger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_PYKOKORO_CACHE = PROJECT_ROOT / ".cache" / "pykokoro"
HAS_KOKORO = importlib.util.find_spec("kokoro") is not None
HAS_PYKOKORO = importlib.util.find_spec("pykokoro") is not None


def split_clauses(text: str, min_chars: int = 18) -> list[str]:
    """Micro-chunks text at clause boundaries so Kokoro achieves <= 45ms TTFB."""
    parts = [p.strip() for p in re.split(r"(?<=[.!?;,:])\s+", text.strip()) if p.strip()]
    if not parts:
        return []
    merged: list[str] = []
    buf = ""
    for part in parts:
        buf = f"{buf} {part}".strip() if buf else part
        if len(buf) >= min_chars or part.endswith((".", "?", "!")):
            merged.append(buf)
            buf = ""
    if buf:
        merged.append(buf)
    return merged


# English grapheme-to-phonetic-unit clusters ordered longest-first for G2P duration estimation
_DIGRAPH_PHONEMES: list[tuple[str, str, float]] = [
    ("tion", "fric_vowel", 180.0),
    ("sion", "fric_vowel", 180.0),
    ("igh", "vowel_long", 125.0),
    ("ee", "vowel_long", 110.0),
    ("oo", "vowel_long", 110.0),
    ("ea", "vowel_long", 105.0),
    ("ai", "vowel_long", 105.0),
    ("oa", "vowel_long", 105.0),
    ("ou", "vowel_long", 110.0),
    ("ow", "vowel_long", 105.0),
    ("sh", "fricative", 82.0),
    ("ch", "affricate", 88.0),
    ("th", "fricative", 72.0),
    ("ph", "fricative", 75.0),
    ("ng", "nasal", 74.0),
    ("ck", "stop", 60.0),
]

_PHONEME_CLASS_MS: dict[str, float] = {
    "a": 88.0, "e": 82.0, "i": 78.0, "o": 88.0, "u": 82.0, "y": 72.0,
    "f": 76.0, "s": 82.0, "v": 66.0, "z": 74.0, "h": 58.0,
    "m": 68.0, "n": 64.0, "l": 60.0, "r": 62.0, "w": 62.0,
    "b": 52.0, "d": 50.0, "g": 54.0, "p": 56.0, "t": 54.0, "k": 58.0,
    "j": 78.0, "c": 62.0, "q": 66.0, "x": 92.0,
}


def decompose_word_phonemes(word: str) -> list[tuple[str, float]]:
    """Decomposes a word into phonetic unit tuples `(phoneme_class, nominal_ms)`."""
    clean = re.sub(r"[^a-zA-Z0-9]", "", word.lower())
    if not clean:
        return [("pause", 60.0)]

    units: list[tuple[str, float]] = []
    i = 0
    while i < len(clean):
        matched = False
        for digraph, pclass, dur in _DIGRAPH_PHONEMES:
            if clean.startswith(digraph, i):
                units.append((pclass, dur))
                i += len(digraph)
                matched = True
                break
        if matched:
            continue

        ch = clean[i]
        if ch.isdigit():
            units.append(("vowel_long", 135.0))
        elif ch in "aeiou":
            units.append(("vowel", _PHONEME_CLASS_MS[ch]))
        elif ch in "fsvzh":
            units.append(("fricative", _PHONEME_CLASS_MS[ch]))
        elif ch in "mnlrw":
            units.append(("sonorant", _PHONEME_CLASS_MS[ch]))
        else:
            units.append(("stop", _PHONEME_CLASS_MS.get(ch, 55.0)))
        i += 1

    if word.endswith((".", "?", "!")):
        units.append(("pause", 115.0))
    elif word.endswith((",", ";", ":")):
        units.append(("pause", 65.0))
    else:
        units.append(("pause", 28.0))
    return units


class KokoroEngine(BaseStreamingTTS):
    """Kokoro-82M streaming synthesizer with phoneme-token and acoustic-valley alignment."""

    def __init__(
        self,
        voice: str = "af_heart",
        sample_rate_hz: int = 24000,
        clause_chunk_min_chars: int = 18,
        load_pipeline: bool = False,
        model_quality: str = "q8",
        cache_dir: str | Path | None = None,
    ) -> None:
        self.voice = voice
        self.sample_rate_hz = sample_rate_hz
        self.clause_chunk_min_chars = clause_chunk_min_chars
        self.model_quality = model_quality
        self.cache_dir = Path(cache_dir) if cache_dir is not None else DEFAULT_PYKOKORO_CACHE
        self._pipeline = None
        self._pykokoro_synth = None
        self._segment_seq = 0

        if load_pipeline and HAS_PYKOKORO:
            try:
                from pykokoro import SynthesisConfig, TokenizerConfig  # type: ignore[import-not-found]
                from pykokoro.synthesizer import KokoroSynthesizer  # type: ignore[import-not-found]

                has_espeak_loader = importlib.util.find_spec("espeakng_loader") is not None
                self.cache_dir.mkdir(parents=True, exist_ok=True)
                cfg = SynthesisConfig(
                    voice=voice,
                    model_quality=model_quality,  # type: ignore[arg-type]
                    provider="cpu",
                    cache_dir=self.cache_dir,
                    tokenizer_config=TokenizerConfig(fallback="espeak" if has_espeak_loader else "none"),
                )
                self._pykokoro_synth = KokoroSynthesizer(cfg)
                logger.info("pykokoro_onnx_loaded", voice=voice, quality=model_quality, cache=str(self.cache_dir))
            except Exception as exc:
                logger.warning("pykokoro_load_failed_checking_fallback", error=str(exc))
                self._pykokoro_synth = None

        if load_pipeline and self._pykokoro_synth is None and HAS_KOKORO:
            try:
                from kokoro import KPipeline  # type: ignore[import-not-found]

                self._pipeline = KPipeline(lang_code="a")
                logger.info("kokoro_pipeline_loaded", voice=voice)
            except Exception as exc:
                logger.warning("kokoro_pipeline_load_failed_using_phonetic_synth", error=str(exc))
                self._pipeline = None

    @property
    def pipeline_loaded(self) -> bool:
        return self._pykokoro_synth is not None or self._pipeline is not None

    def close(self) -> None:
        if self._pykokoro_synth is not None:
            try:
                self._pykokoro_synth.close()
            except Exception:
                pass
            self._pykokoro_synth = None

    async def synthesize_stream(
        self,
        text: str,
        start_word_idx: int = 0,
        start_offset_ms: float = 0.0,
    ) -> AsyncIterator[SynthesizedChunk]:
        clauses = split_clauses(text, min_chars=self.clause_chunk_min_chars)
        if not clauses:
            return

        word_idx = start_word_idx
        cursor_ms = start_offset_ms

        for idx, clause in enumerate(clauses):
            t0 = time.perf_counter_ns()
            words = [w for w in clause.split() if w]
            if not words:
                continue

            if self._pykokoro_synth is not None:
                pcm_bytes, alignments, next_cursor_ms = await asyncio.to_thread(
                    self._synth_pykokoro,
                    clause,
                    words,
                    word_idx,
                    cursor_ms,
                )
            elif self._pipeline is not None:
                pcm_bytes, alignments, next_cursor_ms = await asyncio.to_thread(
                    self._synth_kokoro,
                    clause,
                    words,
                    word_idx,
                    cursor_ms,
                )
            else:
                pcm_bytes, alignments, next_cursor_ms = self._synth_phonetic_pcm(
                    words,
                    word_idx,
                    cursor_ms,
                )

            ttfb_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
            word_idx += len(words)
            cursor_ms = next_cursor_ms

            yield SynthesizedChunk(
                pcm_s16le=pcm_bytes,
                sample_rate_hz=self.sample_rate_hz,
                word_alignments=alignments,
                ttfb_ms=round(ttfb_ms, 3),
                is_final=(idx == len(clauses) - 1),
            )

    def _synth_pykokoro(
        self,
        clause: str,
        words: list[str],
        start_word_idx: int,
        start_offset_ms: float,
    ) -> tuple[bytes, list[SpeculativeToken], float]:
        assert self._pykokoro_synth is not None
        from pykokoro.synthesis_types import SynthesisSegment  # type: ignore[import-not-found]

        self._segment_seq += 1
        segment = SynthesisSegment(
            id=f"seg_{self._segment_seq:05d}",
            text=clause,
            language="en-us",
            voice=self.voice,
        )
        rendered = self._pykokoro_synth.synthesize(segment)
        waveform = np.asarray(rendered.audio, dtype=np.float32)
        sr = int(rendered.sample_rate or self.sample_rate_hz)
        if sr != self.sample_rate_hz and waveform.size > 0:
            from scipy.signal import resample_poly

            from math import gcd

            g = gcd(self.sample_rate_hz, sr)
            waveform = resample_poly(waveform, self.sample_rate_hz // g, sr // g).astype(np.float32)
            sr_for_timing = int(rendered.sample_rate or self.sample_rate_hz)
        else:
            sr_for_timing = sr

        pcm_int16 = np.clip(waveform * 32767.0, -32768.0, 32767.0).astype(np.int16)
        total_ms = (pcm_int16.size / self.sample_rate_hz) * 1000.0
        timings = list(getattr(rendered, "word_timings", ()) or ())

        if len(timings) == len(words):
            alignments = [
                SpeculativeToken(
                    idx=start_word_idx + i,
                    word=words[i],
                    start_ms=round(start_offset_ms + wt.start_seconds(sr_for_timing) * 1000.0, 2),
                    end_ms=round(
                        max(
                            start_offset_ms + wt.start_seconds(sr_for_timing) * 1000.0 + 1.0,
                            start_offset_ms + wt.end_seconds(sr_for_timing) * 1000.0,
                        ),
                        2,
                    ),
                    committed=False,
                )
                for i, wt in enumerate(timings)
            ]
            return pcm_int16.tobytes(), alignments, start_offset_ms + total_ms

        if timings:
            # Map each whitespace word span [c_start, c_end) to overlapping Kokoro WordTiming spans
            alignments = []
            cursor = 0
            last_end_ms = start_offset_ms
            for i, word in enumerate(words):
                pos = clause.find(word, cursor)
                if pos == -1:
                    pos = cursor
                c_end = pos + len(word)
                cursor = c_end
                matched = [
                    wt
                    for wt in timings
                    if wt.char_end > pos and wt.char_start < c_end
                ]
                if matched:
                    s_ms = start_offset_ms + min(wt.start_seconds(sr_for_timing) for wt in matched) * 1000.0
                    e_ms = start_offset_ms + max(wt.end_seconds(sr_for_timing) for wt in matched) * 1000.0
                else:
                    s_ms = last_end_ms
                    e_ms = last_end_ms + max(25.0, (total_ms - (last_end_ms - start_offset_ms)) / max(1, len(words) - i))
                s_ms = max(last_end_ms, s_ms)
                e_ms = max(s_ms + 1.0, e_ms)
                last_end_ms = e_ms
                alignments.append(
                    SpeculativeToken(
                        idx=start_word_idx + i,
                        word=word,
                        start_ms=round(s_ms, 2),
                        end_ms=round(e_ms, 2),
                        committed=False,
                    )
                )
            return pcm_int16.tobytes(), alignments, start_offset_ms + total_ms

        alignments, end_ms = self._align_words_phonetic_acoustic(
            words=words,
            waveform=waveform,
            sample_rate_hz=self.sample_rate_hz,
            start_word_idx=start_word_idx,
            start_offset_ms=start_offset_ms,
        )
        return pcm_int16.tobytes(), alignments, end_ms

    def _synth_kokoro(
        self,
        clause: str,
        words: list[str],
        start_word_idx: int,
        start_offset_ms: float,
    ) -> tuple[bytes, list[SpeculativeToken], float]:
        assert self._pipeline is not None
        chunks: list[np.ndarray] = []
        token_timings: list[tuple[str, float, float]] = []
        chunk_offset_ms = start_offset_ms

        for result in self._pipeline(clause, voice=self.voice):
            # Support both kokoro>=0.9 Result objects (.audio, .tokens) and 3-tuples
            audio_arr = getattr(result, "audio", None)
            if audio_arr is None and isinstance(result, tuple) and len(result) >= 3:
                audio_arr = result[2]
            if audio_arr is None:
                continue
            wav = np.asarray(audio_arr, dtype=np.float32)
            chunks.append(wav)
            chunk_dur_ms = (wav.size / self.sample_rate_hz) * 1000.0

            tokens = getattr(result, "tokens", None)
            if tokens:
                for tok in tokens:
                    tok_text = str(getattr(tok, "text", "")).strip()
                    s_ts = getattr(tok, "start_ts", None)
                    e_ts = getattr(tok, "end_ts", None)
                    if tok_text and s_ts is not None and e_ts is not None:
                        token_timings.append(
                            (tok_text, chunk_offset_ms + float(s_ts) * 1000.0, chunk_offset_ms + float(e_ts) * 1000.0)
                        )
            chunk_offset_ms += chunk_dur_ms

        if not chunks:
            return self._synth_phonetic_pcm(words, start_word_idx, start_offset_ms)

        waveform = np.concatenate(chunks)
        pcm_int16 = np.clip(waveform * 32767.0, -32768.0, 32767.0).astype(np.int16)
        total_ms = (pcm_int16.size / self.sample_rate_hz) * 1000.0

        # Prefer exact Kokoro token start_ts/end_ts when emitted
        if len(token_timings) == len(words):
            alignments = [
                SpeculativeToken(
                    idx=start_word_idx + i,
                    word=words[i],
                    start_ms=round(s_ms, 2),
                    end_ms=round(e_ms, 2),
                    committed=False,
                )
                for i, (_, s_ms, e_ms) in enumerate(token_timings)
            ]
            return pcm_int16.tobytes(), alignments, start_offset_ms + total_ms

        # Otherwise align using phonetic G2P durations snapped to RMS energy valleys in the waveform
        alignments, end_ms = self._align_words_phonetic_acoustic(
            words=words,
            waveform=waveform,
            sample_rate_hz=self.sample_rate_hz,
            start_word_idx=start_word_idx,
            start_offset_ms=start_offset_ms,
        )
        return pcm_int16.tobytes(), alignments, end_ms

    def _synth_phonetic_pcm(
        self,
        words: list[str],
        start_word_idx: int,
        start_offset_ms: float,
    ) -> tuple[bytes, list[SpeculativeToken], float]:
        """Synthesizes phoneme-class acoustic waveforms (vowels/fricatives/stops/pauses)
        and records exact acoustic sample boundaries per word.
        """
        rng = np.random.default_rng(sum(ord(c) for w in words for c in w) % 10000)
        segments: list[np.ndarray] = []
        alignments: list[SpeculativeToken] = []
        cursor_ms = start_offset_ms

        for offset, word in enumerate(words):
            units = decompose_word_phonemes(word)
            word_samples: list[np.ndarray] = []
            for pclass, dur_ms in units:
                n = max(80, int(round((dur_ms / 1000.0) * self.sample_rate_hz)))
                t = np.arange(n, dtype=np.float32) / self.sample_rate_hz
                if pclass == "pause":
                    seg = np.zeros(n, dtype=np.float32)
                elif pclass in ("fricative", "affricate"):
                    noise = rng.normal(0.0, 0.14, size=n).astype(np.float32)
                    seg = noise * np.hanning(n).astype(np.float32)
                elif pclass == "stop":
                    burst = rng.normal(0.0, 0.18, size=n).astype(np.float32)
                    env = np.exp(-np.linspace(0.0, 5.0, n, dtype=np.float32))
                    seg = burst * env
                else:
                    f0 = 165.0 + (22.0 if "long" in pclass else 10.0) * np.sin(2.0 * np.pi * 3.0 * t)
                    voiced = (
                        0.55 * np.sin(2.0 * np.pi * f0 * t)
                        + 0.30 * np.sin(2.0 * np.pi * (f0 * 2.0) * t)
                        + 0.15 * np.sin(2.0 * np.pi * (f0 * 3.0) * t)
                    )
                    seg = voiced * np.hanning(n).astype(np.float32) * 0.35
                word_samples.append(seg)

            word_wave = np.concatenate(word_samples)
            actual_ms = (word_wave.size / self.sample_rate_hz) * 1000.0
            pcm_seg = np.clip(word_wave * 32767.0, -32768.0, 32767.0).astype(np.int16)
            segments.append(pcm_seg)

            alignments.append(
                SpeculativeToken(
                    idx=start_word_idx + offset,
                    word=word,
                    start_ms=round(cursor_ms, 2),
                    end_ms=round(cursor_ms + actual_ms, 2),
                    committed=False,
                )
            )
            cursor_ms += actual_ms

        full_pcm = np.concatenate(segments) if segments else np.zeros(0, dtype=np.int16)
        return full_pcm.tobytes(), alignments, cursor_ms

    @staticmethod
    def _align_words_phonetic_acoustic(
        words: list[str],
        waveform: np.ndarray,
        sample_rate_hz: int,
        start_word_idx: int,
        start_offset_ms: float,
    ) -> tuple[list[SpeculativeToken], float]:
        """Aligns words using phonetic unit durations snapped to local waveform RMS energy valleys."""
        total_ms = (waveform.size / sample_rate_hz) * 1000.0
        phoneme_durations = [sum(dur for _, dur in decompose_word_phonemes(w)) for w in words]
        total_nom = max(1.0, sum(phoneme_durations))

        # Compute short-time RMS envelope in 5ms frames for acoustic valley snapping
        hop = max(1, int(0.005 * sample_rate_hz))
        frame_rms = np.array(
            [
                float(np.sqrt(np.mean(waveform[i : i + hop] ** 2) + 1e-12))
                for i in range(0, max(1, waveform.size - hop + 1), hop)
            ],
            dtype=np.float32,
        )

        cursor_ms = start_offset_ms
        accum_nom = 0.0
        alignments: list[SpeculativeToken] = []

        for idx, (word, nom_dur) in enumerate(zip(words, phoneme_durations)):
            accum_nom += nom_dur
            if idx == len(words) - 1:
                next_ms = start_offset_ms + total_ms
            else:
                expected_rel_ms = total_ms * (accum_nom / total_nom)
                # Search +-35ms window around phonetic boundary for lowest acoustic energy valley
                center_frame = int(expected_rel_ms / 5.0)
                lo = max(0, center_frame - 7)
                hi = min(frame_rms.size, center_frame + 8)
                if hi > lo:
                    valley_idx = lo + int(np.argmin(frame_rms[lo:hi]))
                    snapped_rel_ms = valley_idx * 5.0
                    next_ms = max(cursor_ms + 25.0, start_offset_ms + snapped_rel_ms)
                else:
                    next_ms = start_offset_ms + expected_rel_ms

            alignments.append(
                SpeculativeToken(
                    idx=start_word_idx + idx,
                    word=word,
                    start_ms=round(cursor_ms, 2),
                    end_ms=round(next_ms, 2),
                    committed=False,
                )
            )
            cursor_ms = next_ms

        return alignments, start_offset_ms + total_ms
