"""Configuration boundaries. Importing this module needs neither models nor Assist."""
import os
import warnings
from dataclasses import field
from pathlib import Path
from typing import Annotated, Literal, get_args

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, ValidationError, field_validator, model_validator
from pydantic.dataclasses import dataclass

from sage_protocol import Profile


def json_number(value):
    """Allow numeric conversions without accepting booleans or strings."""
    if type(value) not in (int, float):
        raise ValueError("expected a number")
    return value


Number = Annotated[float, Field(strict=False), BeforeValidator(json_number)]
Level = Annotated[Number, Field(ge=0)]
Probability = Annotated[Number, Field(ge=0, le=1)]
Integer = Annotated[int, Field(strict=False), BeforeValidator(json_number)]
Count = Annotated[Integer, Field(ge=0)]
Array = BeforeValidator(lambda v: tuple(v) if isinstance(v, list) else v)


class Settings(BaseModel):
    model_config = ConfigDict(strict=True, frozen=True, extra="forbid", allow_inf_nan=False)

    @model_validator(mode="before")
    @classmethod
    def optional_defaults(cls, data):
        # Preserve explicit null where it has meaning (e.g. unlimited frame memory).
        if not isinstance(data, dict):
            return data
        values = data.copy()
        for key, value in data.items():
            field = cls.model_fields.get(key)
            if (value is None and field is not None and not field.is_required()
                    and type(None) not in get_args(field.annotation)):
                del values[key]
        return values


class Policy(Settings):
    unprompted_replies: bool = False
    speak_admitted: bool = True
    reply_min_speech_ms: Number = 250
    reply_min_rms: Level = .005
    # Experimental. Speech tokens owed per character of reply text; 0 keeps one fixed second of speech per unit.
    speech_tokens_per_char: Annotated[float, Field(ge=0, le=5)] = 0.0
    speech_pace_min: Annotated[int, Field(strict=True, ge=2, le=26)] = 8
    speech_pace_max: Annotated[int, Field(strict=True, ge=26, le=60)] = 34
    prime_silence_units: Count = 2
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
    near_start_db: Number = 4
    near_clear_db: Number = 7
    near_min_db: Number = 10
    near_coherent_db: Number = 15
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
    near_quiet_clean_rms: Level = .02
    near_quiet_db: Number = 10
    near_pass_rms: Level = .04
    near_pass_db: Number = 4
    near_pass_trained_db: Number = 7
    near_weak_raw_rms: Level = .04
    near_coherent_rms: Level = .006
    near_cold_db: Number = 7
    near_trained_rms: Level = .006
    near_unknown_power: Level = .25
    near_continuity_rms: Level = .02
    near_cold_train_coherence: Probability = .70
    near_train_rms: Level = .002
    echo_warmup_ms: Annotated[int, Field(strict=True, ge=0, le=60000)] = 4000
    aec_search_rms: Level = .006
    aec_delay_ms: Count = 180
    tail_closing_probability: Probability = .9
    tail_overlap_probability: Probability = .98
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
    queue_limit: Integer = Field(16, ge=1)
    history_limit: Integer = Field(500, ge=1)


class Decision(Settings):
    decode: Literal["greedy", "sampling"] = "greedy"
    temperature: Number = .7
    top_k: Integer = 100
    top_p: Probability = .8
    listen_scale: Number = 1.
    listen_top_k: Integer | None = None


class HostedLLM(Settings):
    base_url: str | None = None
    model: str
    api_key: str | None = Field(None, repr=False)
    api_key_env: str | None = None
    extra: dict | None = None  # opaque provider extension


class LLM(HostedLLM):
    base_url: str


class Whisper(Settings):
    model: str
    device: str = "auto"
    compute_type: str = "default"
    language: str | None = "en"


class Auditor(Settings):
    llm: LLM | None = None
    options: dict | None = None


class HostedConfig(Settings):
    llm: HostedLLM | None = None  # injected reference factories can supply their own model
    whisper: Whisper | None = None
    supervisor: dict | None = None
    auditor: Auditor | None = None
    fast_check: dict | None = None
    names: Annotated[tuple[str, ...], Array] = ()
    audit: Literal["separate", "merged", "shadow"] = "separate"
    check_thinking: bool = True
    checks: bool | None = None
    early_handoff: bool = False
    judged_address: bool = False
    attention_s: Level = 20.
    plain_grant_delay_s: Level = 1.

    @model_validator(mode="before")
    @classmethod
    def warn_unknown(cls, data):
        if isinstance(data, dict):
            for key in data.keys() - cls.model_fields.keys():
                warnings.warn(f"ignoring unknown setting assist.{key}", FutureWarning, stacklevel=2)
            return {k: v for k, v in data.items() if k in cls.model_fields and v is not None}
        return data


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
    bits: Integer = 16
    vision: bool = True
    tail: Literal["spread", "oneshot"] = "spread"
    store: str = "runs"
    ttl_days: Integer | Number = 7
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
    assist_bias: Number = 3.
    assist_units: Count = 3
    assist_after: Count = 1
    assist_min_speech_ms: Count = 300
    barge_in: bool = True
    batching: bool = False
    precision_switch: bool = False
    max_conversations: Integer = Field(2, ge=1)
    admit_busy_max: Number | None = .9
    admit_wait_max: Number | None = .5
    admit_memory_margin_gib: Number | None = 1.
    conversation_gib: Number | None = 2.2
    first_conversation_gib: Number | None = 4.5
    uds: str | None = None
    host: str = "127.0.0.1"
    port: Integer = Field(18080, ge=0, le=65535)

    @field_validator("assist")
    @classmethod
    def empty_assist(cls, value):
        return None if value is not None and not value.model_fields_set else value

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
            if values.get("assist") is not None and not isinstance(values["assist"], dict):
                raise ValueError("assist must be an object")
            target = values["assist"] = (values.get("assist") or {}).copy()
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
        if cfg.assist and cfg.assist.llm.base_url is None:
            raise ValueError("assist.llm.base_url is required")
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
    assist_bias: Number = ProcessConfig().assist_bias
    tail: Literal["spread", "oneshot"] = "spread"
    camera: bool = False
    supervised: bool = False
    voice: str = "default"
    record: bool = False
    max_seconds: Integer = ProcessConfig().max_session_seconds
    check_thinking: bool = True
    checks: bool | None = None
    owner: Literal["server", "client"] = "server"
    capture_mode: Literal["cancelled", "raw"] = "cancelled"
    cleaned_audio: bool | Literal["linear", "aec3"] | None = None
    interrupt_response: bool = True
    attention_s: Count | Level | None = None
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
            checks=hello["checks"] if isinstance(hello.get("checks"), bool) else assist.checks,
            check_thinking=hello["check_thinking"] if isinstance(hello.get("check_thinking"), bool) else assist.check_thinking,
        )
