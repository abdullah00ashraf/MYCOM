"""Typed YAML and environment configuration loader for the full-duplex calling agent."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = PROJECT_ROOT / "config"


class RuntimeSettings(BaseModel):
    model_config = ConfigDict(extra="ignore")

    execution_mode: Literal["cascade", "omni"] = "cascade"
    sample_rate_hz: int = Field(default=16000, ge=8000, le=48000)
    outbound_sample_rate_hz: int = Field(default=24000, ge=8000, le=48000)
    frame_duration_ms: int = Field(default=20, ge=10, le=60)
    channels: int = Field(default=1, ge=1, le=2)
    enable_video_arbitration: bool = True
    video_sample_fps: int = Field(default=2, ge=1, le=5)
    video_burst_fps: int = Field(default=2, ge=1, le=5)
    video_idle_fps: int = Field(default=1, ge=1, le=5)
    enable_live_asr_load: bool = False
    enable_live_tts_load: bool = False
    tts_accelerator: Literal["auto", "cpu_mt", "directml", "openvino_ir"] = "auto"
    tts_ov_device: Literal["auto", "cpu", "gpu"] = "auto"
    tts_first_clause_max_words: int = Field(default=5, ge=3, le=10)
    tts_clause_max_words: int = Field(default=14, ge=4, le=30)
    default_persona_id: str = "aria_ops"


class TransportSettings(BaseModel):
    model_config = ConfigDict(extra="ignore")

    livekit_url: str = "ws://localhost:7880"
    livekit_api_key: str = "devkey"
    livekit_api_secret: str = "secret_replace_in_prod"
    ring_buffer_capacity_ms: int = Field(default=8000, ge=200)
    flush_target_ms: float = Field(default=15.0, gt=0.0)
    jitter_buffer_compensation_ms: float = Field(default=45.0, ge=0.0)
    aec_enabled: bool = True
    noise_suppression: bool = True
    auto_gain_control: bool = True


class MemorySettings(BaseModel):
    model_config = ConfigDict(extra="ignore")

    recovery_cache_ttl_sec: float = Field(default=6.0, gt=0.0)
    word_commit_threshold_ratio: float = Field(default=0.5, ge=0.0, le=1.0)
    max_committed_turns: int = Field(default=200, ge=10)
    redis_url: str = "redis://redis:6379/0"
    checkpoint_ttl_sec: int = Field(default=3600, ge=60)
    enable_remote_redis: bool = False


class ReasoningSettings(BaseModel):
    model_config = ConfigDict(extra="ignore")

    speculative_prefetch_enabled: bool = True
    pause_prefetch_min_silence_ms: float = Field(default=250.0, ge=50.0)
    llm_timeout_sec: float = Field(default=15.0, gt=0.5)
    reconciler_timeout_ms: float = Field(default=25.0, ge=5.0, le=30000.0)
    max_tokens: int = Field(default=320, ge=16)
    temperature: float = Field(default=0.3, ge=0.0, le=2.0)
    primary_url: str = "http://vllm-primary:8000/v1"
    primary_model: str = "Qwen/Qwen2.5-14B-Instruct-AWQ"
    reconciler_url: str = "http://vllm-reconciler:8001/v1"
    reconciler_model: str = "Qwen/Qwen2.5-3B-Instruct"
    use_remote_llm: bool = False


class InterruptWeights(BaseModel):
    model_config = ConfigDict(extra="ignore")

    w1_vad: float = 0.35
    w2_duration: float = 0.25
    w3_energy: float = 0.20
    w4_lip_motion: float = 0.20
    w5_nod_suppression: float = 0.18
    tau_bc_ms: float = 380.0
    kappa_ms: float = 65.0
    energy_ratio_cap: float = 4.0
    theta_backchannel_max: float = 0.52
    theta_hard_barge_in: float = 0.72


class EOTWeights(BaseModel):
    model_config = ConfigDict(extra="ignore")

    alpha_eou: float = 0.55
    beta_falling_pitch: float = 0.25
    gamma_gaze_engaged: float = 0.20
    theta_commit: float = 0.62
    min_pause_eval_ms: float = 250.0


class ArbitratorSettings(BaseModel):
    model_config = ConfigDict(extra="ignore")

    vad_model_path: str = "training/artifacts/silero_vad_v5.onnx"
    speech_threshold: float = 0.50
    stop_threshold: float = 0.30
    min_silence_ms: float = 250.0
    window_size_samples: int = 320
    interrupt_score: InterruptWeights = Field(default_factory=InterruptWeights)
    eot_score: EOTWeights = Field(default_factory=EOTWeights)
    backchannel_affirmations: tuple[str, ...] = (
        "uh-huh",
        "uh huh",
        "mm-hmm",
        "mm hmm",
        "yeah",
        "yep",
        "right",
        "okay",
        "ok",
        "sure",
        "got it",
        "i see",
    )
    imperative_stops: tuple[str, ...] = (
        "wait",
        "stop",
        "hold on",
        "actually",
        "cancel",
        "never mind",
        "scratch that",
        "pause",
        "excuse me",
    )
    onnx_classifier_enabled: bool = False
    onnx_classifier_path: str = "training/artifacts/backchannel_arbitrator_int8.onnx"
    onnx_blend_weight: float = 0.35


class AgentConfig(BaseModel):
    model_config = ConfigDict(extra="ignore")

    runtime: RuntimeSettings = Field(default_factory=RuntimeSettings)
    transport: TransportSettings = Field(default_factory=TransportSettings)
    memory: MemorySettings = Field(default_factory=MemorySettings)
    reasoning: ReasoningSettings = Field(default_factory=ReasoningSettings)
    arbitrator: ArbitratorSettings = Field(default_factory=ArbitratorSettings)
    mode_profile: dict[str, Any] = Field(default_factory=dict)


def _load_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as handle:
        loaded = yaml.safe_load(handle)
    return loaded if isinstance(loaded, dict) else {}


def _parse_bool(raw: str | None, default: bool) -> bool:
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def load_agent_config(config_dir: Path | None = None) -> AgentConfig:
    """Loads YAML profiles and applies environment variable overrides."""
    base_dir = config_dir or CONFIG_DIR
    default_yaml = _load_yaml(base_dir / "default.yaml")
    thresholds_yaml = _load_yaml(base_dir / "turn_arbitrator_thresholds.yaml")

    runtime_raw = dict(default_yaml.get("runtime", {}))
    transport_raw = dict(default_yaml.get("transport", {}))
    memory_raw = dict(default_yaml.get("memory", {}))
    reasoning_raw = dict(default_yaml.get("reasoning", {}))

    mode = os.getenv("AGENT_EXECUTION_MODE", runtime_raw.get("execution_mode", "cascade")).lower()
    if mode not in {"cascade", "omni"}:
        mode = "cascade"
    runtime_raw["execution_mode"] = mode

    mode_file = "cascade_mode.yaml" if mode == "cascade" else "omni_mode.yaml"
    mode_profile = _load_yaml(base_dir / mode_file)

    mode_reasoning = mode_profile.get("reasoning", {})
    mode_reconciler = mode_profile.get("intent_reconciler", {})
    reasoning_raw.setdefault("primary_url", mode_reasoning.get("primary_url", "http://vllm-primary:8000/v1"))
    reasoning_raw.setdefault("primary_model", mode_reasoning.get("primary_model", "Qwen/Qwen2.5-14B-Instruct-AWQ"))
    reasoning_raw.setdefault("reconciler_url", mode_reconciler.get("reconciler_url", "http://vllm-reconciler:8001/v1"))
    reasoning_raw.setdefault("reconciler_model", mode_reconciler.get("reconciler_model", "Qwen/Qwen2.5-3B-Instruct"))

    # Environment variable overrides aligned with .env.example
    runtime_raw["enable_video_arbitration"] = _parse_bool(
        os.getenv("ENABLE_VIDEO_ARBITRATION"),
        bool(runtime_raw.get("enable_video_arbitration", True)),
    )
    if "VIDEO_SAMPLE_FPS" in os.environ:
        runtime_raw["video_sample_fps"] = int(os.environ["VIDEO_SAMPLE_FPS"])
    runtime_raw["enable_live_asr_load"] = _parse_bool(
        os.getenv("ENABLE_LIVE_ASR_LOAD"),
        bool(runtime_raw.get("enable_live_asr_load", False)),
    )
    runtime_raw["enable_live_tts_load"] = _parse_bool(
        os.getenv("ENABLE_LIVE_TTS_LOAD"),
        bool(runtime_raw.get("enable_live_tts_load", False)),
    )
    if "TTS_ACCELERATOR" in os.environ:
        runtime_raw["tts_accelerator"] = os.getenv("TTS_ACCELERATOR", "auto").strip().lower()
    if "TTS_OV_DEVICE" in os.environ:
        runtime_raw["tts_ov_device"] = os.getenv("TTS_OV_DEVICE", "auto").strip().lower()
    if "TTS_FIRST_CLAUSE_MAX_WORDS" in os.environ:
        runtime_raw["tts_first_clause_max_words"] = int(os.environ["TTS_FIRST_CLAUSE_MAX_WORDS"])
    if "TTS_CLAUSE_MAX_WORDS" in os.environ:
        runtime_raw["tts_clause_max_words"] = int(os.environ["TTS_CLAUSE_MAX_WORDS"])
    if "BOT_PERSONA_ID" in os.environ:
        runtime_raw["default_persona_id"] = os.getenv("BOT_PERSONA_ID", "aria_ops").strip()

    transport_raw["livekit_url"] = os.getenv("LIVEKIT_URL", transport_raw.get("livekit_url", "ws://localhost:7880"))
    transport_raw["livekit_api_key"] = os.getenv("LIVEKIT_API_KEY", transport_raw.get("livekit_api_key", "devkey"))
    transport_raw["livekit_api_secret"] = os.getenv(
        "LIVEKIT_API_SECRET",
        transport_raw.get("livekit_api_secret", "secret_replace_in_prod"),
    )
    if "JITTER_BUFFER_COMPENSATION_MS" in os.environ:
        transport_raw["jitter_buffer_compensation_ms"] = float(os.environ["JITTER_BUFFER_COMPENSATION_MS"])

    memory_raw["redis_url"] = os.getenv("REDIS_URL", memory_raw.get("redis_url", "redis://redis:6379/0"))
    memory_raw["enable_remote_redis"] = _parse_bool(
        os.getenv("USE_REMOTE_REDIS"),
        bool(memory_raw.get("enable_remote_redis", False)),
    )

    reasoning_raw["speculative_prefetch_enabled"] = _parse_bool(
        os.getenv("SPECULATIVE_PREFETCH_ENABLED"),
        bool(reasoning_raw.get("speculative_prefetch_enabled", True)),
    )
    reasoning_raw["use_remote_llm"] = _parse_bool(
        os.getenv("USE_REMOTE_LLM"),
        bool(reasoning_raw.get("use_remote_llm", False)),
    )
    reasoning_raw["primary_url"] = os.getenv("VLLM_PRIMARY_URL", reasoning_raw["primary_url"])
    reasoning_raw["primary_model"] = os.getenv("VLLM_PRIMARY_MODEL", reasoning_raw["primary_model"])
    reasoning_raw["reconciler_url"] = os.getenv("VLLM_RECONCILER_URL", reasoning_raw["reconciler_url"])
    reasoning_raw["reconciler_model"] = os.getenv("VLLM_RECONCILER_MODEL", reasoning_raw["reconciler_model"])
    if "LLM_TIMEOUT_SEC" in os.environ:
        reasoning_raw["llm_timeout_sec"] = float(os.environ["LLM_TIMEOUT_SEC"])
    if "RECONCILER_TIMEOUT_MS" in os.environ:
        reasoning_raw["reconciler_timeout_ms"] = float(os.environ["RECONCILER_TIMEOUT_MS"])

    vad_cfg = thresholds_yaml.get("vad", {})
    int_cfg = dict(thresholds_yaml.get("interrupt_score", {}))
    eot_cfg = dict(thresholds_yaml.get("eot_score", {}))
    lex_cfg = thresholds_yaml.get("lexicons", {})
    onnx_cfg = thresholds_yaml.get("onnx_classifier", {})

    if "BARGE_IN_THRESHOLD" in os.environ:
        int_cfg["theta_hard_barge_in"] = float(os.environ["BARGE_IN_THRESHOLD"])
    if "BACKCHANNEL_MAX_MS" in os.environ:
        int_cfg["tau_bc_ms"] = float(os.environ["BACKCHANNEL_MAX_MS"])

    arbitrator = ArbitratorSettings(
        vad_model_path=str(vad_cfg.get("model_path", "training/artifacts/silero_vad_v5.onnx")),
        speech_threshold=float(vad_cfg.get("speech_threshold", 0.50)),
        stop_threshold=float(vad_cfg.get("stop_threshold", 0.30)),
        min_silence_ms=float(vad_cfg.get("min_silence_ms", 250.0)),
        window_size_samples=int(vad_cfg.get("window_size_samples", 320)),
        interrupt_score=InterruptWeights(**int_cfg),
        eot_score=EOTWeights(**eot_cfg),
        backchannel_affirmations=tuple(lex_cfg.get("backchannel_affirmations", ArbitratorSettings().backchannel_affirmations)),
        imperative_stops=tuple(lex_cfg.get("imperative_stops", ArbitratorSettings().imperative_stops)),
        onnx_classifier_enabled=bool(onnx_cfg.get("enabled", False)),
        onnx_classifier_path=str(onnx_cfg.get("model_path", "training/artifacts/backchannel_arbitrator_int8.onnx")),
        onnx_blend_weight=float(onnx_cfg.get("blend_weight", 0.35)),
    )

    return AgentConfig(
        runtime=RuntimeSettings(**runtime_raw),
        transport=TransportSettings(**transport_raw),
        memory=MemorySettings(**memory_raw),
        reasoning=ReasoningSettings(**reasoning_raw),
        arbitrator=arbitrator,
        mode_profile=mode_profile,
    )
