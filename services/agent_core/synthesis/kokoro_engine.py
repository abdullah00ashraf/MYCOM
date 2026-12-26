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
DEFAULT_OV_KOKORO_CACHE = PROJECT_ROOT / ".cache" / "openvino_kokoro"
HAS_KOKORO = importlib.util.find_spec("kokoro") is not None
HAS_PYKOKORO = importlib.util.find_spec("pykokoro") is not None
HAS_OPENVINO = importlib.util.find_spec("openvino") is not None


_DANGLING_TAIL_WORDS = frozenset(
    {"the", "a", "an", "to", "for", "of", "in", "on", "at", "by", "with", "and", "or", "your", "my", "its", "their"}
)


def _split_chunk_bounded(text: str, max_words: int, avoid_dangling_tail: bool = False) -> tuple[str, str]:
    """Extracts a natural head clause up to `max_words` from `text` and returns `(head, remainder)`."""
    words = [w for w in text.strip().split() if w]
    if not words:
        return "", ""
    if len(words) <= max_words:
        return " ".join(words), ""

    # Prefer natural punctuation boundary inside [2 .. max_words]
    for i in range(1, min(len(words), max_words)):
        if words[i].endswith((",", ";", ":", ".", "?", "!", "—", "-")):
            return " ".join(words[: i + 1]), " ".join(words[i + 1 :])

    cut = max_words
    if avoid_dangling_tail and cut >= 4:
        tail = words[cut - 1].lower().rstrip(",.;:!?")
        if tail in _DANGLING_TAIL_WORDS:
            cut -= 1
    return " ".join(words[:cut]), " ".join(words[cut:])


def split_streaming_clauses(
    text: str,
    first_clause_max_words: int = 5,
    second_clause_max_words: int = 5,
    clause_max_words: int = 14,
) -> list[str]:
    """Asymmetric progressive clause splitter minimizing TTFA on Clause 1 with 0-underrun ramp.

    Clause 1 emits in [4..first_clause_max_words] words (avoiding dangling articles/prepositions).
    Clause 2 scales to `second_clause_max_words` (`~8` words) while Clause 1 drains,
    and Clause 3+ batches up to `clause_max_words` (`~14` words) for peak sustained RTF.
    """
    cleaned = re.sub(r"\s+", " ", text.strip())
    if not cleaned:
        return []

    clauses: list[str] = []
    head, rem = _split_chunk_bounded(cleaned, max(3, first_clause_max_words), avoid_dangling_tail=True)
    if head:
        clauses.append(head)

    if rem:
        clause2_parts = [p.strip() for p in re.split(r"(?<=[.!?;,:])\s+", rem) if p.strip()]
        if clause2_parts and len(clause2_parts[0].split()) <= second_clause_max_words:
            c2 = clause2_parts[0]
            rest_text = " ".join(clause2_parts[1:])
        else:
            c2, rest_text = _split_chunk_bounded(rem, max(4, second_clause_max_words), avoid_dangling_tail=True)
        if c2:
            clauses.append(c2)
        if rest_text:
            clauses.extend(split_clauses(rest_text, min_chars=18, max_words=max(6, clause_max_words)))

    return clauses


def split_clauses(text: str, min_chars: int = 12, max_words: int = 14) -> list[str]:
    """Micro-chunks text at clause boundaries so streaming TTS achieves low TTFA."""
    parts = [p.strip() for p in re.split(r"(?<=[.!?;,:])\s+", text.strip()) if p.strip()]
    if not parts:
        return []
    merged: list[str] = []
    buf = ""
    for part in parts:
        candidate = f"{buf} {part}".strip() if buf else part
        if buf and len(candidate.split()) > max_words:
            merged.append(buf)
            buf = part
        else:
            buf = candidate
        if len(buf) >= min_chars or buf.endswith((".", "?", "!")) or len(buf.split()) >= max_words:
            merged.append(buf)
            buf = ""
    if buf:
        merged.append(buf)

    # Cap any single sentence exceeding max_words cleanly on word boundaries
    bounded: list[str] = []
    for clause in merged:
        words = clause.split()
        if len(words) <= max_words:
            bounded.append(clause)
        else:
            for i in range(0, len(words), max_words):
                bounded.append(" ".join(words[i : i + max_words]))
    return bounded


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
    """Kokoro-82M streaming synthesizer with phoneme-token and OpenVINO duration alignment."""

    def __init__(
        self,
        voice: str = "af_heart",
        sample_rate_hz: int = 24000,
        clause_chunk_min_chars: int = 12,
        first_clause_max_words: int = 5,
        clause_max_words: int = 14,
        load_pipeline: bool = False,
        model_quality: str = "q8",
        cache_dir: str | Path | None = None,
        accelerator: str = "auto",
        ov_device: str = "auto",
        ov_cache_dir: str | Path | None = None,
    ) -> None:
        self.voice = voice
        self.sample_rate_hz = sample_rate_hz
        self.clause_chunk_min_chars = clause_chunk_min_chars
        self.first_clause_max_words = max(3, first_clause_max_words)
        self.clause_max_words = max(self.first_clause_max_words, clause_max_words)
        self.model_quality = model_quality
        self.cache_dir = Path(cache_dir) if cache_dir is not None else DEFAULT_PYKOKORO_CACHE
        self.ov_cache_dir = Path(ov_cache_dir) if ov_cache_dir is not None else DEFAULT_OV_KOKORO_CACHE
        self.accelerator = accelerator
        self.ov_device = ov_device.lower()
        self.ov_device_active = "none"
        self.backend_name = "phonetic_dsp"
        self.last_rtf: float = 0.0
        self.last_ttfa_ms: float = 0.0

        self._pipeline = None
        self._pykokoro_synth = None
        self._ov_compiled = None
        self._ov_g2p = None
        self._ov_g2p_cfg = None
        self._ov_voices: dict[str, np.ndarray] = {}
        self._owns_pipeline = True
        self._segment_seq = 0

        if load_pipeline and accelerator in ("auto", "openvino_ir") and HAS_OPENVINO and HAS_PYKOKORO:
            self._try_load_openvino_ir()

        if load_pipeline and self._ov_compiled is None and HAS_PYKOKORO:
            try:
                from pykokoro import SynthesisConfig, TokenizerConfig  # type: ignore[import-not-found]
                from pykokoro.synthesizer import KokoroSynthesizer  # type: ignore[import-not-found]

                has_espeak_loader = importlib.util.find_spec("espeakng_loader") is not None
                self.cache_dir.mkdir(parents=True, exist_ok=True)
                prov = "auto" if accelerator == "directml" else "cpu"
                cfg = SynthesisConfig(
                    voice=voice,
                    model_quality=model_quality,  # type: ignore[arg-type]
                    provider=prov,  # type: ignore[arg-type]
                    cache_dir=self.cache_dir,
                    tokenizer_config=TokenizerConfig(fallback="espeak" if has_espeak_loader else "none"),
                )
                self._pykokoro_synth = KokoroSynthesizer(cfg)
                self.backend_name = f"pykokoro_{prov}"
                logger.info(
                    "pykokoro_onnx_loaded",
                    voice=voice,
                    quality=model_quality,
                    provider=prov,
                    cache=str(self.cache_dir),
                )
            except Exception as exc:
                logger.warning("pykokoro_load_failed_checking_fallback", error=str(exc))
                self._pykokoro_synth = None

        if load_pipeline and self._ov_compiled is None and self._pykokoro_synth is None and HAS_KOKORO:
            try:
                from kokoro import KPipeline  # type: ignore[import-not-found]

                self._pipeline = KPipeline(lang_code="a")
                self.backend_name = "kokoro"
                logger.info("kokoro_pipeline_loaded", voice=voice)
            except Exception as exc:
                logger.warning("kokoro_pipeline_load_failed_using_phonetic_synth", error=str(exc))
                self._pipeline = None

    def _try_load_openvino_ir(self) -> None:
        xml_path = self.ov_cache_dir / "openvino_model.xml"
        if not xml_path.exists():
            return
        try:
            import openvino as ov  # type: ignore[import-not-found]
            from pykokoro import SynthesisConfig, TokenizerConfig  # type: ignore[import-not-found]
            from pykokoro.prepared_g2p import PreparedG2PAdapter  # type: ignore[import-not-found]

            core = ov.Core()
            # Based on empirical Iris Xe vs CPU P-core parity benchmark, "auto" locks CPU (2 threads)
            target_dev = "GPU" if self.ov_device == "gpu" and "GPU" in core.available_devices else "CPU"
            ov_cfg: dict[str, str] = (
                {}
                if target_dev == "GPU"
                else {"PERFORMANCE_HINT": "LATENCY", "INFERENCE_NUM_THREADS": "2"}
            )
            try:
                compiled = core.compile_model(str(xml_path), target_dev, ov_cfg)
            except Exception as gpu_exc:
                if target_dev == "GPU":
                    logger.warning("openvino_gpu_fallback_to_cpu", error=str(gpu_exc))
                    target_dev = "CPU"
                    compiled = core.compile_model(
                        str(xml_path),
                        "CPU",
                        {"PERFORMANCE_HINT": "LATENCY", "INFERENCE_NUM_THREADS": "2"},
                    )
                else:
                    raise

            has_espeak_loader = importlib.util.find_spec("espeakng_loader") is not None
            g2p_cfg = SynthesisConfig(
                voice=self.voice,
                tokenizer_config=TokenizerConfig(fallback="espeak" if has_espeak_loader else "none"),
            )
            self._ov_compiled = compiled
            self._ov_g2p = PreparedG2PAdapter()
            self._ov_g2p_cfg = g2p_cfg
            self._load_ov_voice(self.voice)
            self.ov_device_active = target_dev
            self.backend_name = "openvino_ir" if target_dev == "CPU" else "openvino_ir_gpu"
            logger.info(
                "openvino_kokoro_loaded",
                voice=self.voice,
                device=target_dev,
                cache=str(self.ov_cache_dir),
            )
        except Exception as exc:
            logger.warning("openvino_kokoro_load_failed", error=str(exc))
            self._ov_compiled = None

    def _load_ov_voice(self, voice: str) -> np.ndarray:
        if voice in self._ov_voices:
            return self._ov_voices[voice]
        vpath = self.ov_cache_dir / "voices" / f"{voice}.bin"
        if not vpath.exists():
            vpath = self.ov_cache_dir / "voices" / "af_heart.bin"
        arr = np.fromfile(str(vpath), dtype=np.float32).reshape(-1, 1, 256)
        self._ov_voices[voice] = arr
        return arr

    def set_voice(self, voice: str) -> None:
        self.voice = voice
        if self._ov_compiled is not None:
            self._load_ov_voice(voice)

    @property
    def pipeline_loaded(self) -> bool:
        return (
            self._ov_compiled is not None
            or self._pykokoro_synth is not None
            or self._pipeline is not None
        )

    def share_compiled_from(self, source: KokoroEngine) -> bool:
        """Reuses compiled OpenVINO/pykokoro/kokoro runtime weights without blocking per-session init."""
        if source._ov_compiled is not None:
            self._ov_compiled = source._ov_compiled
            self._ov_g2p = source._ov_g2p
            self._ov_g2p_cfg = source._ov_g2p_cfg
            self._ov_voices = source._ov_voices
            self.ov_device_active = source.ov_device_active
            self.backend_name = source.backend_name
            self._owns_pipeline = False
            return True
        if source._pykokoro_synth is not None:
            self._pykokoro_synth = source._pykokoro_synth
            self.backend_name = source.backend_name
            self._owns_pipeline = False
            return True
        if source._pipeline is not None:
            self._pipeline = source._pipeline
            self.backend_name = source.backend_name
            self._owns_pipeline = False
            return True
        return False

    def close(self) -> None:
        if self._owns_pipeline and self._pykokoro_synth is not None:
            try:
                self._pykokoro_synth.close()
            except Exception:
                pass
        self._pykokoro_synth = None
        self._ov_compiled = None
        self._pipeline = None

    async def synthesize_single_clause(
        self,
        text: str,
        voice: str | None = None,
        start_word_idx: int = 0,
        start_offset_ms: float = 0.0,
    ) -> tuple[bytes, list[SpeculativeToken], float, float]:
        """Synthesizes a single clause cleanly, returning `(pcm_bytes, alignments, end_ms, wall_ms)`."""
        words = [w for w in text.split() if w]
        if not words:
            return b"", [], start_offset_ms, 0.0

        active_voice = voice or self.voice
        t0 = time.perf_counter_ns()
        if self._ov_compiled is not None:
            pcm_bytes, alignments, next_cursor_ms = await asyncio.to_thread(
                self._synth_openvino_ir,
                text,
                words,
                start_word_idx,
                start_offset_ms,
                active_voice,
            )
        elif self._pykokoro_synth is not None:
            pcm_bytes, alignments, next_cursor_ms = await asyncio.to_thread(
                self._synth_pykokoro,
                text,
                words,
                start_word_idx,
                start_offset_ms,
                active_voice,
            )
        elif self._pipeline is not None:
            pcm_bytes, alignments, next_cursor_ms = await asyncio.to_thread(
                self._synth_kokoro,
                text,
                words,
                start_word_idx,
                start_offset_ms,
                active_voice,
            )
        else:
            pcm_bytes, alignments, next_cursor_ms = self._synth_phonetic_pcm(
                words,
                start_word_idx,
                start_offset_ms,
            )

        wall_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
        audio_ms = (len(pcm_bytes) / 2.0 / self.sample_rate_hz) * 1000.0
        if wall_ms > 0.0 and audio_ms > 0.0:
            self.last_rtf = round(audio_ms / wall_ms, 3)
        return pcm_bytes, alignments, next_cursor_ms, wall_ms

    async def synthesize_stream(
        self,
        text: str,
        start_word_idx: int = 0,
        start_offset_ms: float = 0.0,
    ) -> AsyncIterator[SynthesizedChunk]:
        clauses = split_streaming_clauses(
            text,
            first_clause_max_words=self.first_clause_max_words,
            clause_max_words=self.clause_max_words,
        )
        if not clauses:
            return

        word_idx = start_word_idx
        emitted_samples = 0

        for idx, clause in enumerate(clauses):
            clause_offset_ms = start_offset_ms + (emitted_samples * 1000.0) / self.sample_rate_hz
            pcm_bytes, alignments, _, ttfb_ms = await self.synthesize_single_clause(
                clause,
                voice=self.voice,
                start_word_idx=word_idx,
                start_offset_ms=clause_offset_ms,
            )
            if not pcm_bytes:
                continue

            if idx == 0:
                self.last_ttfa_ms = round(ttfb_ms, 2)
            emitted_samples += len(pcm_bytes) // 2
            word_idx += len(alignments)

            yield SynthesizedChunk(
                pcm_s16le=pcm_bytes,
                sample_rate_hz=self.sample_rate_hz,
                word_alignments=alignments,
                ttfb_ms=round(ttfb_ms, 3),
                is_final=(idx == len(clauses) - 1),
            )

    def _synth_openvino_ir(
        self,
        clause: str,
        words: list[str],
        start_word_idx: int,
        start_offset_ms: float,
        voice_id: str | None = None,
    ) -> tuple[bytes, list[SpeculativeToken], float]:
        assert self._ov_compiled is not None and self._ov_g2p is not None and self._ov_g2p_cfg is not None
        from pykokoro.synthesis_types import SynthesisSegment  # type: ignore[import-not-found]

        self._segment_seq += 1
        active_voice = voice_id or self.voice
        lang = "en-gb" if active_voice.startswith(("bf_", "bm_")) else "en-us"
        segment = SynthesisSegment(
            id=f"seg_{self._segment_seq:05d}",
            text=clause,
            language=lang,
            voice=active_voice,
        )
        prep = self._ov_g2p.phonemize(segment, self._ov_g2p_cfg)
        voices = self._load_ov_voice(active_voice)
        max_tokens = min(508, max(2, voices.shape[0] - 2))
        ids = list(prep.token_ids)[:max_tokens]
        if not ids:
            return self._synth_phonetic_pcm(words, start_word_idx, start_offset_ms)

        ref_s = voices[min(len(ids), voices.shape[0] - 1)]
        req = self._ov_compiled.create_infer_request()
        res = req.infer(
            {
                "input_ids": np.array([[0, *ids, 0]], dtype=np.int64),
                "ref_s": np.asarray(ref_s, dtype=np.float32),
                "speed": np.array([1.0], dtype=np.float32),
            }
        )
        waveform = np.asarray(res["waveform"], dtype=np.float32).reshape(-1)
        pred_dur = np.asarray(res["phonemes"], dtype=np.float32).reshape(-1)

        if self.sample_rate_hz != 24000 and waveform.size > 0:
            from math import gcd
            from scipy.signal import resample_poly

            g = gcd(self.sample_rate_hz, 24000)
            waveform = resample_poly(waveform, self.sample_rate_hz // g, 24000 // g).astype(np.float32)

        pcm_int16 = np.clip(waveform * 32767.0, -32768.0, 32767.0).astype(np.int16)
        total_ms = (pcm_int16.size / self.sample_rate_hz) * 1000.0
        dur_sum = max(1.0, float(pred_dur.sum()))
        ms_per_unit = total_ms / dur_sum

        # Build char-span timings directly from IR pred_dur[1:-1] + G2PAlignmentToken spans
        tok_spans: list[tuple[int, int, float, float]] = []
        dur_cursor = 1  # skip SOS padding at index 0
        cum_units = float(pred_dur[0]) if pred_dur.size > 0 else 0.0
        for gtok in prep.alignment_tokens:
            span = int(getattr(gtok, "model_span_token_count", 0) or 0)
            active = int(getattr(gtok, "model_token_count", span) or span)
            if dur_cursor + span > max(0, pred_dur.size - 1):
                break
            start_units = cum_units
            active_units = float(pred_dur[dur_cursor : dur_cursor + max(1, min(active, span))].sum())
            span_units = float(pred_dur[dur_cursor : dur_cursor + span].sum())
            s_ms = start_offset_ms + start_units * ms_per_unit
            e_ms = start_offset_ms + (start_units + max(0.05, active_units)) * ms_per_unit
            tok_spans.append((int(gtok.char_start), int(gtok.char_end), s_ms, e_ms))
            cum_units += span_units
            dur_cursor += span

        if tok_spans:
            alignments: list[SpeculativeToken] = []
            cursor = 0
            last_end_ms = start_offset_ms
            for i, word in enumerate(words):
                pos = clause.find(word, cursor)
                if pos == -1:
                    pos = cursor
                c_end = pos + len(word)
                cursor = c_end
                matched = [sp for sp in tok_spans if sp[1] > pos and sp[0] < c_end]
                if matched:
                    s_ms = min(sp[2] for sp in matched)
                    e_ms = max(sp[3] for sp in matched)
                else:
                    s_ms = last_end_ms
                    remaining = max(0.0, (start_offset_ms + total_ms) - last_end_ms)
                    e_ms = last_end_ms + max(25.0, remaining / max(1, len(words) - i))
                s_ms = max(last_end_ms, s_ms)
                e_ms = min(start_offset_ms + total_ms, max(s_ms + 1.0, e_ms))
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

    def _synth_pykokoro(
        self,
        clause: str,
        words: list[str],
        start_word_idx: int,
        start_offset_ms: float,
        voice_id: str | None = None,
    ) -> tuple[bytes, list[SpeculativeToken], float]:
        assert self._pykokoro_synth is not None
        from pykokoro.synthesis_types import SynthesisSegment  # type: ignore[import-not-found]

        self._segment_seq += 1
        active_voice = voice_id or self.voice
        segment = SynthesisSegment(
            id=f"seg_{self._segment_seq:05d}",
            text=clause,
            language="en-gb" if active_voice.startswith(("bf_", "bm_")) else "en-us",
            voice=active_voice,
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
        voice_id: str | None = None,
    ) -> tuple[bytes, list[SpeculativeToken], float]:
        assert self._pipeline is not None
        chunks: list[np.ndarray] = []
        token_timings: list[tuple[str, float, float]] = []
        chunk_offset_ms = start_offset_ms

        for result in self._pipeline(clause, voice=voice_id or self.voice):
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
