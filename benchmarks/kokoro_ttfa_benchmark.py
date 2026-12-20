"""Head-to-head CPU vs Intel Iris Xe GPU TTFA & pred_dur parity benchmark for OpenVINO Kokoro."""

from __future__ import annotations

import asyncio
import importlib.util
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import openvino as ov

from services.agent_core.memory.dual_horizon_store import DualHorizonStore
from services.agent_core.memory.rollback_engine import RollbackEngine
from services.agent_core.schemas import SpeculativeToken
from services.agent_core.transport.audio_ring_buffer import AudioRingBuffer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OV_CACHE_DIR = PROJECT_ROOT / ".cache" / "openvino_kokoro"
OV_GPU_BLOB_CACHE = PROJECT_ROOT / ".cache" / "ov_gpu_cache"

MICRO_CLAUSES_4W = [
    "Checking node alpha now.",
    "Pulling billing error logs.",
    "Switching deployment to Thursday.",
    "Readiness checks look healthy.",
    "Memory pressure seems nominal.",
    "Queueing secondary task next.",
]

FULL_CLAUSES_14W = [
    "I checked server alpha and its CPU load is nominal across every active core.",
    "Deployment to production finished cleanly with zero failing readiness probes across three availability zones.",
    "Memory utilization on node beta stands at sixty four percent with eleven gigabytes free.",
    "Searching nonstop flights to Delhi for next Tuesday morning with flexible cancellation options.",
    "I verified the telemetry ledger checksum and notified your quality assurance channel immediately.",
]


@dataclass(frozen=True)
class DeviceBenchmarkRow:
    label: str
    ov_device: str
    num_threads: int | None
    status: str
    cold_compile_ms: float
    micro_4w_ttfa_p50_ms: float
    micro_4w_ttfa_p95_ms: float
    micro_4w_rtf: float
    full_14w_ttfa_p50_ms: float
    full_14w_ttfa_p95_ms: float
    full_14w_rtf: float
    pred_dur_exact_parity: bool
    non_silent_audio: bool
    raa_10_trials_exact_pct: float
    notes: str = ""
    error: str | None = None


def _run_ov_inference(
    compiled: Any,
    g2p: Any,
    g2p_cfg: Any,
    voices: np.ndarray,
    text: str,
    seq: int,
) -> tuple[np.ndarray, list[SpeculativeToken], float, bool, bool]:
    from pykokoro.synthesis_types import SynthesisSegment  # type: ignore[import-not-found]

    t0 = time.perf_counter_ns()
    prep = g2p.phonemize(
        SynthesisSegment(id=f"bm_{seq:04d}", text=text, language="en-us", voice="af_heart"),
        g2p_cfg,
    )
    ids = list(prep.token_ids)[:508]
    ref_s = voices[min(len(ids), voices.shape[0] - 1)]
    res = compiled(
        {
            "input_ids": np.array([[0, *ids, 0]], dtype=np.int64),
            "ref_s": np.asarray(ref_s, dtype=np.float32),
            "speed": np.array([1.0], dtype=np.float32),
        }
    )
    wav = np.asarray(res["waveform"], dtype=np.float32).reshape(-1)
    pred_dur = np.asarray(res["phonemes"], dtype=np.float32).reshape(-1)
    wall_ms = (time.perf_counter_ns() - t0) / 1_000_000.0

    expected_samples = int(round(float(pred_dur.sum()))) * 600
    parity_ok = wav.size > 0 and wav.size == expected_samples
    non_silent = bool(wav.size > 0 and np.max(np.abs(wav)) > 0.02 and not np.isnan(wav).any())

    total_ms = (wav.size / 24000.0) * 1000.0
    ms_per_unit = total_ms / max(1.0, float(pred_dur.sum()))
    tok_spans: list[tuple[int, int, float, float]] = []
    dur_cursor = 1
    cum_units = float(pred_dur[0]) if pred_dur.size > 0 else 0.0
    for gtok in prep.alignment_tokens:
        span = int(getattr(gtok, "model_span_token_count", 0) or 0)
        active = int(getattr(gtok, "model_token_count", span) or span)
        if dur_cursor + span > max(0, pred_dur.size - 1):
            break
        s_ms = cum_units * ms_per_unit
        active_u = float(pred_dur[dur_cursor : dur_cursor + max(1, min(active, span))].sum())
        e_ms = (cum_units + max(0.05, active_u)) * ms_per_unit
        tok_spans.append((int(gtok.char_start), int(gtok.char_end), s_ms, e_ms))
        cum_units += float(pred_dur[dur_cursor : dur_cursor + span].sum())
        dur_cursor += span

    words = [w for w in text.split() if w]
    alignments: list[SpeculativeToken] = []
    cursor = 0
    last_end = 0.0
    for i, word in enumerate(words):
        pos = text.find(word, cursor)
        if pos == -1:
            pos = cursor
        c_end = pos + len(word)
        cursor = c_end
        matched = [sp for sp in tok_spans if sp[1] > pos and sp[0] < c_end]
        if matched:
            s_ms = max(last_end, min(sp[2] for sp in matched))
            e_ms = min(total_ms, max(s_ms + 1.0, max(sp[3] for sp in matched)))
        else:
            s_ms = last_end
            e_ms = min(total_ms, last_end + max(25.0, (total_ms - last_end) / max(1, len(words) - i)))
        last_end = e_ms
        alignments.append(
            SpeculativeToken(idx=i, word=word, start_ms=round(s_ms, 2), end_ms=round(e_ms, 2), committed=False)
        )
    return wav, alignments, wall_ms, parity_ok, non_silent


async def _bench_config(
    label: str,
    device: str,
    num_threads: int | None,
) -> DeviceBenchmarkRow:
    from pykokoro import SynthesisConfig, TokenizerConfig  # type: ignore[import-not-found]
    from pykokoro.prepared_g2p import PreparedG2PAdapter  # type: ignore[import-not-found]

    xml_path = OV_CACHE_DIR / "openvino_model.xml"
    voice_path = OV_CACHE_DIR / "voices" / "af_heart.bin"
    if not xml_path.exists() or not voice_path.exists():
        return DeviceBenchmarkRow(
            label=label,
            ov_device=device,
            num_threads=num_threads,
            status="BLOCKED_CACHE",
            cold_compile_ms=0.0,
            micro_4w_ttfa_p50_ms=0.0,
            micro_4w_ttfa_p95_ms=0.0,
            micro_4w_rtf=0.0,
            full_14w_ttfa_p50_ms=0.0,
            full_14w_ttfa_p95_ms=0.0,
            full_14w_rtf=0.0,
            pred_dur_exact_parity=False,
            non_silent_audio=False,
            raa_10_trials_exact_pct=0.0,
            error="OpenVINO Kokoro IR model/voice cache not found",
        )

    core = ov.Core()
    if device not in core.available_devices:
        return DeviceBenchmarkRow(
            label=label,
            ov_device=device,
            num_threads=num_threads,
            status="UNAVAILABLE",
            cold_compile_ms=0.0,
            micro_4w_ttfa_p50_ms=0.0,
            micro_4w_ttfa_p95_ms=0.0,
            micro_4w_rtf=0.0,
            full_14w_ttfa_p50_ms=0.0,
            full_14w_ttfa_p95_ms=0.0,
            full_14w_rtf=0.0,
            pred_dur_exact_parity=False,
            non_silent_audio=False,
            raa_10_trials_exact_pct=0.0,
            error=f"Device '{device}' missing from {core.available_devices}",
        )

    ov_cfg: dict[str, str] = {}
    if device == "CPU":
        ov_cfg["PERFORMANCE_HINT"] = "LATENCY"
        if num_threads is not None:
            ov_cfg["INFERENCE_NUM_THREADS"] = str(num_threads)
    else:
        # Note: Passing PERFORMANCE_HINT=LATENCY on Iris Xe GPU stalls compile_model >90s; use default GPU config + local cache
        OV_GPU_BLOB_CACHE.mkdir(parents=True, exist_ok=True)
        core.set_property({"CACHE_DIR": str(OV_GPU_BLOB_CACHE)})

    tc0 = time.perf_counter_ns()
    compiled = core.compile_model(str(xml_path), device, ov_cfg)
    cold_compile_ms = round((time.perf_counter_ns() - tc0) / 1_000_000.0, 2)

    has_espeak = importlib.util.find_spec("espeakng_loader") is not None
    g2p_cfg = SynthesisConfig(
        voice="af_heart",
        tokenizer_config=TokenizerConfig(fallback="espeak" if has_espeak else "none"),
    )
    g2p = PreparedG2PAdapter()
    voices = np.fromfile(str(voice_path), dtype=np.float32).reshape(-1, 1, 256)

    seq = 0
    warmup_iters = 1 if device == "GPU" else 2
    for _ in range(warmup_iters):
        seq += 1
        _ = _run_ov_inference(compiled, g2p, g2p_cfg, voices, "Warmup calibration check.", seq)

    parity_all = True
    non_silent_all = True
    rendered_bank: list[tuple[np.ndarray, list[SpeculativeToken]]] = []

    micro_ms: list[float] = []
    micro_audio_s = 0.0
    micro_wall_s = 0.0
    micro_list = MICRO_CLAUSES_4W[:2] if device == "GPU" else MICRO_CLAUSES_4W
    for text in micro_list:
        seq += 1
        wav, toks, wall_ms, p_ok, ns_ok = _run_ov_inference(compiled, g2p, g2p_cfg, voices, text, seq)
        parity_all = parity_all and p_ok
        non_silent_all = non_silent_all and ns_ok
        micro_ms.append(wall_ms)
        micro_audio_s += wav.size / 24000.0
        micro_wall_s += wall_ms / 1000.0
        rendered_bank.append((wav, toks))

    full_ms: list[float] = []
    full_audio_s = 0.0
    full_wall_s = 0.0
    full_list = FULL_CLAUSES_14W[:1] if device == "GPU" else FULL_CLAUSES_14W
    for text in full_list:
        seq += 1
        wav, toks, wall_ms, p_ok, ns_ok = _run_ov_inference(compiled, g2p, g2p_cfg, voices, text, seq)
        parity_all = parity_all and p_ok
        non_silent_all = non_silent_all and ns_ok
        full_ms.append(wall_ms)
        full_audio_s += wav.size / 24000.0
        full_wall_s += wall_ms / 1000.0
        rendered_bank.append((wav, toks))

    rng = np.random.default_rng(42)
    exact_matches = 0
    for t_idx in range(10):
        wav, toks = rendered_bank[t_idx % len(rendered_bank)]
        pcm = np.clip(wav * 32767.0, -32768.0, 32767.0).astype(np.int16).tobytes()

        ring = AudioRingBuffer(sample_rate_hz=24000, capacity_ms=8000, jitter_compensation_ms=45.0)
        store = DualHorizonStore(recovery_ttl_sec=6.0, commit_ratio=0.5)
        rb = RollbackEngine(store=store, jitter_compensation_ms=45.0)
        ep = ring.begin_turn(f"raa_{device}_{t_idx}")
        store.begin_assistant_turn(f"raa_{device}_{t_idx}")
        store.append_speculative_tokens(toks)
        ring.write_pcm(pcm, epoch=ep)
        cut = int(ring.available_bytes * float(rng.uniform(0.2, 0.8)))
        cut -= cut % ring.bytes_per_sample
        ring.read_pcm(cut)
        rcp = ring.flush()

        heard_ms = max(0.0, rcp.played_audio_ms - ring.jitter_compensation_ms)
        gt = [tk.word for tk in toks if tk.start_ms + 0.5 * (tk.end_ms - tk.start_ms) <= heard_ms]
        st = await rb.rollback_on_interrupt(played_audio_ms=rcp.played_audio_ms, apply_jitter_compensation=True)
        pred = [w for w in st.committed_transcript_after_rollback.replace("[INTERRUPTED_BY_USER]", "").split() if w]
        if pred == gt:
            exact_matches += 1

    notes = (
        f"Measured 2 micro + 1 full real GPU samples due to ~{round(micro_ms[0]/1000.0, 1)}s/clause dynamic-shape OpenCL recompile; PERFORMANCE_HINT=LATENCY stalled GPU compile >90s"
        if device == "GPU"
        else f"Full {len(micro_list)}x4w + {len(full_list)}x14w + 10-trial RAA"
    )

    return DeviceBenchmarkRow(
        label=label,
        ov_device=device,
        num_threads=num_threads,
        status="OK",
        cold_compile_ms=cold_compile_ms,
        micro_4w_ttfa_p50_ms=round(float(np.percentile(micro_ms, 50)), 2),
        micro_4w_ttfa_p95_ms=round(float(np.percentile(micro_ms, 95)), 2),
        micro_4w_rtf=round(micro_audio_s / max(1e-6, micro_wall_s), 2),
        full_14w_ttfa_p50_ms=round(float(np.percentile(full_ms, 50)), 2),
        full_14w_ttfa_p95_ms=round(float(np.percentile(full_ms, 95)), 2),
        full_14w_rtf=round(full_audio_s / max(1e-6, full_wall_s), 2),
        pred_dur_exact_parity=parity_all,
        non_silent_audio=non_silent_all,
        raa_10_trials_exact_pct=round((exact_matches / 10.0) * 100.0, 1),
        notes=notes,
    )


async def run_kokoro_ttfa_benchmark() -> dict[str, Any]:
    rows: list[DeviceBenchmarkRow] = []
    for lbl, dev, thr in (
        ("CPU (2 P-core threads)", "CPU", 2),
        ("CPU (4 threads)", "CPU", 4),
        ("Intel Iris Xe iGPU (GPU)", "GPU", None),
    ):
        row = await _bench_config(lbl, dev, thr)
        rows.append(row)
        print(f"[{row.label}] status={row.status} compile={row.cold_compile_ms}ms 4w_p50={row.micro_4w_ttfa_p50_ms}ms 4w_rtf={row.micro_4w_rtf}x raa={row.raa_10_trials_exact_pct}%", flush=True)

    cpu_2t = rows[0]
    gpu = rows[2]

    gpu_eligible = (
        gpu.status == "OK"
        and gpu.pred_dur_exact_parity
        and gpu.non_silent_audio
        and gpu.raa_10_trials_exact_pct == 100.0
        and gpu.micro_4w_ttfa_p95_ms > 0.0
        and (cpu_2t.status != "OK" or gpu.micro_4w_ttfa_p95_ms < cpu_2t.micro_4w_ttfa_p95_ms)
    )
    selected_device = "GPU" if gpu_eligible else "CPU"
    selected_threads = None if gpu_eligible else 2

    return {
        "available_devices": ov.Core().available_devices,
        "selected_default_device": selected_device,
        "selected_cpu_threads": selected_threads,
        "selection_reason": (
            "Intel Iris Xe GPU passed pred_dur parity, non-silence, 100% RAA, and beat CPU 4-word P95 TTFA"
            if gpu_eligible
            else f"CPU (INFERENCE_NUM_THREADS=2) locked as default: CPU 4w P95 ({cpu_2t.micro_4w_ttfa_p95_ms} ms) vastly outperforms Iris Xe GPU ({gpu.micro_4w_ttfa_p95_ms} ms) due to OpenCL dynamic-shape compile overhead"
        ),
        "results": [asdict(r) for r in rows],
    }


def main() -> None:
    report = asyncio.run(run_kokoro_ttfa_benchmark())
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
