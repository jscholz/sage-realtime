"""Configuration boundaries. Importing this module needs neither models nor Assist."""
import os
import warnings
from dataclasses import field
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, ValidationError, field_validator
from pydantic.dataclasses import dataclass

from sage_protocol import Profile

Level = Annotated[float, Field(ge=0)]
Probability = Annotated[float, Field(ge=0, le=1)]
Count = Annotated[int, Field(ge=0)]
Array = BeforeValidator(lambda v: tuple(v) if isinstance(v, list) else v)


class Settings(BaseModel):
    model_config = ConfigDict(strict=True, frozen=True, extra="forbid", allow_inf_nan=False)


class Policy(Settings):
    echo_guard_rms: Level = .015
    speaking_rms: Level = .002
    barge_rms: Level = .02
    barge_probability: Probability = .9
    barge_plain_ms: Count = 200
    barge_near_rms: Level = .025
    barge_near_ms: Count = 96
    barge_strong_probability: Probability = .98
    barge_strong_ms: Count = 64
    near_min_rms: Level = .006
    near_clear_rms: Level = .02
    near_loud_rms: Level = .04
    near_start_db: float = 4
    near_clear_db: float = 7
    near_min_db: float = 10
    near_coherent_db: float = 15
    near_low_coherence: Probability = .45
    near_high_coherence: Probability = .70
    near_max_coherence: Probability = .75
    near_train_coherence: Probability = .80
    near_pass_ratio: Level = .8
    near_weak_peak: Level = .07
    near_quiet_rms: Level = .01
    near_prediction_rms: Level = .002
    near_band_rms: Level = .004
    near_continuity_ratio: Level = .5
    near_prior_power: Level = .25
    aec_delay_ms: Count = 180
    tail_interrupt_rms: Level = .01
    tail_min_remaining_s: Level = 0.
    tail_min_clean: Level = .02
    tail_queued_s: Level = .05
    tail_overlap_ms: Count = 400
    tail_overlap_rms: Level = .08
    grant_ttl_s: Level = 8.
    held_ttl_s: Level = 20.
    wanted_ttl_s: Level = Field(12., le=600)
    call_timeout_s: Level = 120.
    result_authorization_s: Level = 60.
    correction_grant_s: Level = 60.
    result_playback_slack: Level = .5
    playback_grace_s: Level = .5
    playback_lead_s: Level = .2
    max_pending_requests: Count = 4
    queue_limit: int = Field(16, ge=1)
    history_limit: int = Field(500, ge=1)


class Decision(Settings):
    decode: Literal["greedy", "sampling"] = "greedy"
    temperature: float = .7
    top_k: int = 100
    top_p: Probability = .8
    listen_scale: float = 1.
    listen_top_k: int | None = None


class LLM(Settings):
    base_url: str
    model: str
    api_key: str | None = Field(None, repr=False)
    api_key_env: str | None = None
    extra: dict | None = None  # opaque provider extension


class Whisper(Settings):
    model: str
    device: str = "auto"
    compute_type: str = "default"
    language: str | None = "en"


class Template(Settings):
    enable_thinking: bool | None = None


class Options(Settings):
    temperature: float | None = None
    reasoning_effort: str | None = None
    chat_template_kwargs: Template | None = None
    max_tokens: int | None = None
    max_completion_tokens: int | None = None
    top_p: Probability | None = None
    top_k: int | None = None
    seed: int | None = None
    stop: str | Annotated[tuple[str, ...], Array] | None = None
    frequency_penalty: float | None = None
    presence_penalty: float | None = None


class Auditor(Settings):
    llm: LLM | None = None
    options: Options | None = None


class HostedConfig(Settings):
    llm: LLM | None = None  # injected reference factories can supply their own model
    whisper: Whisper | None = None
    supervisor: Options | None = None
    auditor: Auditor | None = None
    fast_check: Options | None = None
    names: Annotated[tuple[str, ...], Array] = ()
    audit: Literal["separate", "merged", "shadow"] = "separate"
    check_thinking: bool = True
    early_handoff: bool = False
    judged_address: bool = False
    attention_s: Level = 20.
    plain_grant_delay_s: Level = 1.


class ProcessConfig(Policy):
    assist: HostedConfig | None = None
    frontend_prompt: str = str(Path(__file__).resolve().parent / "prompts/frontend.txt")
    sound_cache: Literal["float32", "float16", "bfloat16"] = "float32"
    weights: str | None = None
    checkpoint: str | None = None
    sound: str | None = None
    voice: str | None = None
    voices: dict[str, str] = {}
    vad_model: str | None = None
    bits: int = 16
    vision: bool = True
    tail: Literal["spread", "oneshot"] = "spread"
    store: str = "runs"
    ttl_days: int | float = 7
    also_sweep: Annotated[tuple[str, ...], Array] = ()
    keep_frames: bool = True
    record_default: bool = False
    token: str | None = Field(None, repr=False)
    name: str = "Sage Realtime"
    max_session_seconds: Count = 1800
    idle_seconds: Count = 300
    decision: Decision | None = None
    context_window: Annotated[tuple[Count, Count], Array] = (8000, 5000)
    frame_memory: Count | None = 30
    assist_bias: float = 3.
    assist_units: Count = 3
    assist_after: Count = 1
    assist_min_speech_ms: Count = 300
    barge_in: bool = True
    batching: bool = False
    precision_switch: bool = False
    max_conversations: int = Field(2, ge=1)
    admit_busy_max: float | None = .9
    admit_wait_max: float | None = .5
    admit_memory_margin_gib: float | None = 1.
    conversation_gib: float | None = 2.2
    first_conversation_gib: float | None = 4.5
    uds: str | None = None
    host: str = "127.0.0.1"
    port: int = Field(18080, ge=0, le=65535)

    @field_validator("bits")
    @classmethod
    def precision(cls, bits):
        if bits not in (8, 16):
            raise ValueError("must be 8 or 16")
        return bits

    def policy(self) -> Policy:
        return Policy(**self.model_dump(include=set(Policy.model_fields)))


LEGACY = {
    "backend": "assist.llm", "supervisor_backend": "assist.supervisor", "ears_uds": "assist.whisper",
    "check_thinking": "assist.check_thinking", "fast_check_extra": "assist.fast_check",
    "supervisor": "sage_assist", "supervisor_prompt": "sage_assist", "backend_prompt": "sage_assist",
    "echo_rms": "echo_guard_rms",
}


def translate(data):
    if not isinstance(data, dict):
        raise ValueError("service config must be an object")
    retired = [k for k, target in LEGACY.items() if k in data and target == "sage_assist"]
    if retired:
        raise ValueError("retired settings: " + ", ".join(retired))
    values = data.copy()
    for key, path in LEGACY.items():
        if key not in values:
            continue
        note = f"{key} -> {path}"
        value = values.pop(key)
        if key == "ears_uds" and isinstance(value, str):
            raise ValueError(f"retired setting {note}")
        target = values
        if path.startswith("assist."):
            if not isinstance(values.get("assist", {}), dict):
                raise ValueError("assist must be an object")
            target = values["assist"] = values.get("assist", {}).copy()
        field = path.split(".")[-1]
        if field in target:
            raise ValueError(f"conflicting settings {note}")
        warnings.warn(f"deprecated setting {note}", FutureWarning, stacklevel=2)
        target[field] = value
    return values


def resolve(data, environ=None):
    """Validate the file before environment overrides, then expand weights."""
    env = os.environ if environ is None else environ
    try:
        cfg = ProcessConfig.model_validate(translate(data))
        if cfg.assist and not cfg.assist.llm:
            raise ValueError("assist.llm is required")
        overrides = {}
        for key in ("bits", "max_conversations"):
            value = env.get("SAGE_" + key.upper(), "").strip()
            if value:
                try:
                    overrides[key] = int(value)
                except ValueError:
                    raise ValueError(f"{key} must be an integer") from None
        if overrides:
            cfg = ProcessConfig.model_validate({**dict(cfg), **overrides})
    except ValueError as error:
        if isinstance(error, ValidationError):
            message = ", ".join(".".join(map(str, e["loc"])) + " " + e["msg"]
                                for e in error.errors(include_input=False))
        else:
            message = str(error)
        hints = [f"{k} -> {v}" for k, v in LEGACY.items() if isinstance(data, dict) and k in data]
        raise ValueError(", ".join([message, *hints])) from None
    if cfg.weights:
        w = Path(cfg.weights)
        voices = cfg.voices or {p.stem: str(p) for p in sorted((w / "voices").glob("*.safetensors"))}
        cfg = cfg.model_copy(update=dict(checkpoint=cfg.checkpoint or str(w / "checkpoint"),
                                        sound=cfg.sound or str(w / "sound"),
                                        vad_model=cfg.vad_model or str(w / "vad/silero_vad.onnx"),
                                        voices=voices, voice=cfg.voice or next(iter(voices.values()), None)))
    for key in ("checkpoint", "voice", "vad_model"):
        if not getattr(cfg, key):
            raise ValueError(f"setting '{key}' is required")
    return cfg


BIAS_PRESETS = {str(x): x for x in (0, 3, 5)}


def query_options(q, voices):
    hello = {}
    if q.get("voice") in voices:
        hello["voice"] = q["voice"]
    for key in ("supervisor", "barge", "echo"):
        if q.get(key) in ("0", "false", "off"):
            hello[key] = False
    if q.get("record") in ("1", "true", "on"):
        hello["record"] = True
    if q.get("assist") in BIAS_PRESETS:
        hello["assist"] = BIAS_PRESETS[q["assist"]]
    if (q.get("max_seconds") or "").isdigit():
        hello["max_seconds"] = int(q["max_seconds"])
    return hello


def wake_names(names):
    if not isinstance(names, (list, tuple)):
        return []
    return [n.strip() for n in names if isinstance(n, str) and n.strip()][:20]


@dataclass(config=Settings.model_config)
class SessionConfig:
    policy: Policy = field(default_factory=Policy)
    echo_guard: bool = True
    barge_in: bool = True
    assist_bias: float = ProcessConfig().assist_bias
    tail: Literal["spread", "oneshot"] = "spread"
    camera: bool = False
    supervised: bool = False
    voice: str = "default"
    record: bool = False
    max_seconds: int = ProcessConfig().max_session_seconds
    check_thinking: bool = True
    owner: Literal["server", "client"] = "server"
    capture_mode: Literal["cancelled", "raw"] = "cancelled"
    cleaned_audio: bool | Literal["linear", "aec3"] | None = None
    interrupt_response: bool = True
    attention_s: Level | None = None
    profile: Profile | None = None
    units: bool = False
    names: tuple[str, ...] = ()

    @classmethod
    def from_hello(cls, cfg: ProcessConfig, hello, voices, default_voice, hosted):
        assist = cfg.assist or HostedConfig()
        bias = hello.get("assist")
        limit = cfg.max_session_seconds
        if isinstance(hello.get("max_seconds"), int) and hello["max_seconds"] > 0:
            limit = min(limit, int(hello["max_seconds"]))
        return cls(
            policy=cfg.policy(), echo_guard=hello.get("echo") is not False,
            barge_in=cfg.barge_in and hello.get("barge") is not False,
            assist_bias=float(bias) if bias in BIAS_PRESETS.values() else cfg.assist_bias,
            tail=hello.get("tail") if hello.get("tail") in ("spread", "oneshot") else cfg.tail,
            camera=bool(hello.get("camera")) and cfg.vision,
            supervised=hosted and hello.get("supervisor") is not False,
            voice=hello.get("voice") if hello.get("voice") in voices else default_voice,
            record=hello["record"] if isinstance(hello.get("record"), bool) else cfg.record_default,
            max_seconds=limit, names=tuple(wake_names(hello.get("names", assist.names))),
            check_thinking=hello["check_thinking"] if isinstance(hello.get("check_thinking"), bool) else assist.check_thinking,
        )
