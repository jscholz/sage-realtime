r"""The web service around sage_realtime.engine.

    python -m sage_realtime.server --config service.json

One process: it loads the models once, serves the page, and holds one
conversation at a time (a second caller is told the line is busy).

On /ws an accepted conversation gets ready first, then session.updated
with session.sage.assists. ready.backend is {"model":"..."} for a configured
assist or null. Only a hosted assist sends heard, supervisor, answer and
check cards (request/answer with check=true). In "none" mode answer each
request yourself using its task_id as call_id and a JSON string as output:
    {"type":"conversation.item.create","item":{"type":"function_call_output",
      "call_id":"task_...","output":"{\"reply\":\"Paris.\"}"}}

Browser -> server (JSON text frames):
    {"type":"hello", "camera":bool, "tail":"spread"|"oneshot"}          first message
    {"type":"audio", "seq":n, "data":<base64 float32 LE, 16000 samples>,
                     "frame":<base64 JPEG, optional>, "queued":seconds}  one per second
    {"type":"text", "text":"..."}                                        typed input
    {"type":"stop"}
Server -> browser:
    {"type":"ready", ...}   {"type":"busy"}   {"type":"error","message"}   {"type":"bye","reason"}
    {"type":"unit", seq, action, text, end_of_turn, user_speaking, shown:[task ids], compute, ...}
    {"type":"audio", "epoch":n, "reply_id":id, "data":<base64 int16 LE at 24 kHz>}
    {"type":"interrupt", "epoch":n, "reason"}      stop playing everything from older epochs
    {"type":"request", task_id, query}             the model asked the backend something
    {"type":"answer", task_id, status, content, seconds}

Everything in either direction is written to the session's trace.
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import io
import gc
import json
import os
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

import numpy as np
from fastapi import FastAPI, Request, WebSocket          # at module level: the route's type hints are resolved from here
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from sage_protocol import PROTOCOL, Profile

from .. import echo
from .store import Store
from .auth import RedactTokens, accept_socket, access_token

HERE = Path(__file__).parent
PKG = HERE.parent
DEFAULTS = dict(
    assist=None, frontend_prompt=str(PKG / "prompts/frontend.txt"),
    sound_cache="float32",                 # "float16": the sound stage's caches at half precision (-0.43 GB per conversation; not bit-exact)
    weights=None,                          # a weights folder (tools/setup_weights.py): fills checkpoint, sound, voice(s), vad_model
    checkpoint=None, sound=None, voice=None, voices={}, vad_model=None, bits=16, vision=True, tail="spread",
    store="runs", ttl_days=7, also_sweep=[], keep_frames=True, record_default=False, token=None, name="Sage Realtime",
    max_session_seconds=1800, idle_seconds=300, max_pending_requests=4,
    aec_delay_ms=180, tail_interrupt_rms=0.01, tail_min_remaining_s=0.0, result_playback_slack=0.5,
    decision=None,                         # how the voice model picks its words: None = greedy (as the released demo);
                                           # {"decode": "sampling"} = the model's own default (temperature 0.7, top_p 0.8).
                                           # Greedy can lock into repeating the listener word for word (21 Dec: a real call
                                           # repeated 4/4 lines; sampling 0 in 2 of 3 runs); see README.
    context_window=(8000, 5000),           # tokens a conversation remembers: past the first, the oldest are forgotten down to
                                           # the second. Bounds its memory: about 17-18.5 GB at 8 bits with the camera at the
                                           # full 8000 (measured 21 Dec); a 24 GB card next to other programs can use e.g. [6000, 4000].
    frame_memory=30,                       # camera frames kept in memory (newest N; None = all, with a larger memory limit for camera). 20 Dec: same answers, half the memory

    assist_bias=3.0, assist_units=3, assist_after=1, assist_min_speech_ms=300,     # turn-taking help (see engine.Session)
    barge_in=True,
    batching=False,                        # several conversations' language-model steps in one GPU call (see server/batcher.py)
    precision_switch=False,                # the page may switch the language model between 16 and 8 bits (reloads it; only while nobody is talking)
    max_conversations=2,                   # at once, at most: the memory limit, measured per GPU and precision (see docs)
    admit_busy_max=0.9,                    # refuse a new conversation when the GPU's measured load, scaled up by one more
                                           # conversation, would pass this share of the last 10 s (None = no check)
    admit_wait_max=0.5,                    # ... or when a second of audio waited longer than this (s) for the GPU in the last minute
    admit_memory_margin_gib=1.0,           # ... or when the recent peak of GPU memory plus one more conversation would not fit
    conversation_gib=2.2,
    first_conversation_gib=4.5,            # memory the first conversation needs on top of the loaded model (its cache + working
                                           # memory: 4.5 GB measured, 8 bits, 6000-token window, on a 4090)                  # memory one conversation holds, until it has been measured (16 Dec: 2.2 GB)
    uds=None, host="127.0.0.1", port=18080,
)


REPLACEMENTS = {
    "backend": "assist.llm", "supervisor_backend": "assist.supervisor", "ears_uds": "assist.whisper",
    "check_thinking": "assist.check_thinking", "fast_check_extra": "assist.fast_check",
    "supervisor": "sage_assist", "supervisor_prompt": "sage_assist", "backend_prompt": "sage_assist",
}


def wake_names(names):
    if not isinstance(names, (list, tuple)):
        return []
    return [n.strip() for n in names if isinstance(n, str) and n.strip()][:20]


class Service:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.gpu = ThreadPoolExecutor(max_workers=1, thread_name_prefix="gpu")       # every model call runs here, one at a time
        self.batcher = None
        if cfg["batching"]:
            from .batcher import Batcher

            self.batcher = Batcher(on_busy=lambda s, e: self._busy_add(s, e))   # replaces the executor for all GPU work
        self.runtime = None
        self.active: set[str] = set()  # includes handshakes
        self.started = time.time()
        self.served = 0
        self.busy: list[tuple[float, float]] = []    # (start, end) of recent GPU calls, for the load figure
        self.worst_wait = 0.0                        # longest a second of audio waited for the GPU, last minute
        self.worst_wait_at = 0.0
        self.store = Store(cfg["store"], cfg["ttl_days"], tuple(cfg["also_sweep"]), keep_frames=cfg["keep_frames"])
        self.reference = None
        if cfg.get("assist"):
            from .hosted import Reference

            self.reference = Reference(cfg["assist"])
        self.prompt = Path(cfg["frontend_prompt"]).read_text()
        # Voices a caller may choose by name; "voice" (a file) is the default and is always offered.
        self.voices = {str(k): str(v) for k, v in (cfg.get("voices") or {}).items()}
        self.default_voice = next((k for k, v in self.voices.items() if v == str(cfg["voice"])), None) or "default"
        self.voices.setdefault(self.default_voice, str(cfg["voice"]))

    def load(self) -> None:
        import torch

        from ..engine import Runtime

        # The little CPU work per second (spectrogram, speech detector) is faster
        # and steadier on one thread: a thread team stalls for ~0.1 s whenever
        # the machine is busy with something else.
        torch.set_num_threads(1)

        self.runtime = Runtime.load(self.cfg["checkpoint"], voice_wav=self.cfg["voice"], vad_model=self.cfg["vad_model"],
                                    bits=self.cfg["bits"], vision=self.cfg["vision"], sound=self.cfg["sound"], sound_cache=self.cfg["sound_cache"])
        if self.batcher is not None:
            self.batcher.llm = self.runtime.llm

    def reload(self, bits: int) -> None:
        """Load the language model again at another precision (GPU thread). The
        caller makes sure nobody is talking; new callers are told it is starting."""
        import gc

        import torch

        self.runtime = None
        if self.batcher is not None:
            self.batcher.llm = None
        gc.collect()
        torch.cuda.empty_cache()
        self.cfg["bits"] = bits
        self.load()

    def capacity(self) -> int:
        """Conversations at once: as configured with our sound stage; one with the
        original (it has a single global stream)."""
        if self.runtime is not None and not hasattr(self.runtime.vocoder, "fork"):
            return 1
        return max(1, int(self.cfg["max_conversations"]))

    def admission(self) -> tuple[bool, str]:
        """May another conversation start? (ok, reason). A fixed ceiling
        (max_conversations: memory) and a check on measured load (compute): the
        GPU's busy share over the last 10 s, scaled by (n + 1) / n, must stay under
        admit_busy_max, and no second of audio may have waited more than
        admit_wait_max for the GPU in the last minute; and the recent memory peak
        plus one more conversation must fit what this process can use (other
        programs on the GPU subtracted). The load check does not apply to the
        first conversation. All measured, so the same settings hold on any GPU,
        precision or batching choice."""
        n = len(self.active)
        if self.runtime is None or getattr(self, "reloading", False):
            return False, "starting"
        if n >= self.capacity():
            return False, "full"
        # Memory, for every caller including the first: the GPU may be shared with other
        # programs that can allocate memory between calls.
        memory = self.memory_figure()
        margin = self.cfg.get("admit_memory_margin_gib")
        if margin is not None and memory and memory["peak_gib"] + memory["per_conversation_gib"] > memory["total_gib"] - margin:
            return False, "memory"
        if n == 0:
            return True, ""
        figure = self.load_figure()
        busy_max, wait_max = self.cfg.get("admit_busy_max"), self.cfg.get("admit_wait_max")
        if busy_max is not None and figure["busy"] * (n + 1) / n > busy_max:
            return False, "loaded"
        if wait_max is not None and figure["worst_wait_s"] > wait_max:
            return False, "loaded"
        return True, ""

    def memory_figure(self) -> dict:
        """GPU memory for admission: the peak allocated over the last 1-2 minutes
        (the batched rounds' working memory included), what one conversation
        holds (measured: allocated now minus allocated with none, per
        conversation; the configured figure until then), and the card's total."""
        import torch

        if self.runtime is None or not torch.cuda.is_available():
            return {}
        now = time.monotonic()
        allocated = torch.cuda.memory_allocated()
        if not hasattr(self, "base_allocated") or not self.active:
            self.base_allocated = min(getattr(self, "base_allocated", allocated), allocated) if self.active else allocated
        n = len(self.active)
        # The peak describes the conversations running now: start it again whenever their
        # number changes (a finished call's peak, counted plus one more conversation, turned
        # the next caller away for minutes, 21 Dec on the 4090).
        key = (n, self.served)                       # (calls come and go between looks: count starts too)
        if key != getattr(self, "peak_key", None):
            torch.cuda.reset_peak_memory_stats()
            self.peak_previous, self.peak_reset_at, self.peak_key = 0, now, key
        peak = torch.cuda.max_memory_allocated()
        if now - getattr(self, "peak_reset_at", 0.0) > 60.0:
            self.peak_previous = peak
            torch.cuda.reset_peak_memory_stats()
            self.peak_reset_at = now
        measured = (allocated - self.base_allocated) / n / 2**30 if n else 0.0
        per = max(float(self.cfg.get("conversation_gib") or 0.0), measured)
        if n == 0:
            # the first conversation also brings the working memory of its steps
            per = max(per, float(self.cfg.get("first_conversation_gib") or 0.0))
        # Other programs on the same GPU (e.g. an embedding server next to us on a 4090) hold
        # memory we cannot use: count only what is left for this process.
        free, total = torch.cuda.mem_get_info()
        others = max(0, total - free - torch.cuda.memory_reserved())
        return dict(peak_gib=max(peak, getattr(self, "peak_previous", 0)) / 2**30, per_conversation_gib=per,
                    total_gib=(total - others) / 2**30, others_gib=others / 2**30)

    def _busy_add(self, start: float, end: float) -> None:
        self.busy.append((start, end))
        if len(self.busy) > 4000:
            del self.busy[:2000]

    async def run_step(self, make_generator):
        """One conversation-second through the batcher (batching on)."""
        return await asyncio.wrap_future(self.batcher.step(make_generator))

    async def on_gpu(self, fn, *args, **kwargs):
        if self.batcher is not None:
            return await asyncio.wrap_future(self.batcher.call(fn, *args, **kwargs))
        def timed():
            start = time.monotonic()
            try:
                return fn(*args, **kwargs)
            finally:
                end = time.monotonic()
                self.busy.append((start, end))
                if len(self.busy) > 4000:
                    del self.busy[:2000]

        return await asyncio.get_running_loop().run_in_executor(self.gpu, timed)

    def note_wait(self, seconds: float) -> None:
        now = time.monotonic()
        if seconds >= self.worst_wait or now - self.worst_wait_at > 60:
            self.worst_wait, self.worst_wait_at = seconds, now

    def load_figure(self) -> dict:
        """How hard the GPU is working: share of the last 10 s spent on model calls
        (1.0 = saturated: seconds of audio start to queue), worst wait, memory."""
        import torch

        now = time.monotonic()
        busy = sum(max(0.0, min(e, now) - max(s, now - 10.0)) for s, e in self.busy if e > now - 10.0) / 10.0
        memory = dict(reserved_gib=round(torch.cuda.memory_reserved() / 2**30, 2),
                      total_gib=round(torch.cuda.get_device_properties(0).total_memory / 2**30, 2)) if self.runtime is not None else {}
        return dict(busy=round(busy, 3), worst_wait_s=round(self.worst_wait if now - self.worst_wait_at <= 60 else 0.0, 3), **memory)

    async def health(self) -> dict:
        admit, why = self.admission()
        return dict(ready=self.runtime is not None, busy=not admit and self.runtime is not None, busy_reason=why or None, reloading=bool(getattr(self, "reloading", False)),
                    memory={k: round(v, 2) for k, v in self.memory_figure().items()}, precision_switch=bool(self.cfg["precision_switch"]), conversations=len(self.active), max_conversations=self.capacity(), name=self.cfg["name"],
                    runtime=self.runtime.details if self.runtime else None, camera=bool(self.cfg["vision"]),
                    backend=self.reference.describe() if self.reference else None,
                    limits=dict(max_session_seconds=self.cfg["max_session_seconds"], idle_seconds=self.cfg["idle_seconds"], keep_recordings_days=self.cfg["ttl_days"],
                                keep_frames=bool(self.cfg["keep_frames"]), record_default=bool(self.cfg["record_default"])),
                    wake_names=bool(self.reference and self.reference.stt and wake_names(self.cfg["assist"].get("names"))),
                    voices=sorted(self.voices), voice=self.default_voice, load=self.load_figure(), transcribes_listener=bool(self.reference and self.reference.stt),
                    supervisor=bool(self.reference), assist_bias=self.cfg["assist_bias"], tail=self.cfg["tail"],
                    served=self.served, up_seconds=round(time.time() - self.started), token_required=bool(self.cfg["token"]))


@contextmanager
def reservation(service, slot):
    """Check and reserve without yielding the event loop to another caller or reload."""
    admit, why = service.admission()
    if not admit:
        yield admit, why
        return
    service.active.add(slot)
    try:
        yield admit, why
    finally:
        service.active.discard(slot)


def _gone(error: BaseException) -> bool:
    """True when the error only means the page went away (closed, reloaded, lost its connection)."""
    if type(error).__name__ in ("WebSocketDisconnect", "ClientDisconnected", "ConnectionClosed", "ConnectionClosedOK", "ConnectionClosedError"):
        return True
    return isinstance(error, RuntimeError) and "close" in str(error).lower() and ("send" in str(error).lower() or "websocket" in str(error).lower())


def command(message):
    """Translate wire names without letting a client enqueue internal work."""
    kind = message["type"]
    if kind == "session.update":
        return dict(type="settings", event_id=message.get("event_id"), options=(message.get("session") or {}).get("sage", {}))
    if kind == "response.cancel":
        return dict(type="stop_reply")
    if kind == "response.create":
        sage = message.get("sage", {})
        held = sage.get("held_id") if isinstance(sage, dict) else ""
        return dict(type="grant", response_create=True, event_id=message.get("event_id"), held_id=held)
    name = kind.removeprefix("sage.")
    if kind == "sage.speak":
        name = "unknown"
    if name == "frames.clear":
        name = "frames_clear"
    if name not in ("playback", "handover", "quiet", "mute", "cancel", "inject", "keepalive", "frames_clear", "grant", "speak"):
        name = "unknown"
    result = dict(message, type=name)
    result.pop("_local", None)
    return result


class DemoAdapter:
    realtime = False

    def __init__(self, sock):
        self.sock = sock
        self.seq = 0
        self.lock = asyncio.Lock()

    async def send(self, message: dict) -> None:
        async with self.lock:
            await self._write(message)

    async def _write(self, message):
        self.seq += 1
        message = dict(message, seq=self.seq)
        if message["type"] == "audio":
            samples = message["samples"]
            self.driver.trace.played(samples)
            pcm = (np.clip(samples, -1, 1) * 32767).astype("<i2").tobytes()
            message = dict({k: v for k, v in message.items() if k != "samples"}, data=base64.b64encode(pcm).decode())
        await self.sock.send_text(json.dumps(message, ensure_ascii=False))

    # ---- incoming ---------------------------------------------------------
    async def receive(self) -> None:
        try:
            while True:
                message = json.loads(await self.sock.receive_text())
                kind = message.get("type")
                if kind == "audio":
                    samples = np.frombuffer(base64.b64decode(message["data"]), dtype="<f4")
                    if samples.size != 16000 or not np.isfinite(samples).all():
                        raise ValueError("an audio message must hold exactly one second (16000 float32 samples)")
                    message["samples"] = np.clip(samples, -1, 1).astype(np.float32)
                elif kind == "text":
                    message["text"] = str(message.get("text", "")).strip()[:3000]
                elif kind == "conversation.item.create" and not self.driver.hosted:
                    from .realtime import function_output

                    item = message.get("item") or {}
                    if item.get("type") == "function_call_output":
                        await function_output(self.driver, item)
                    continue
                elif kind == "client":                       # what the page observed (playback gaps, errors): trace only
                    self.driver.trace.event("client", {k: v for k, v in message.items() if k != "type"})
                    continue
                elif kind in ("keepalive", "speak", "grant", "frames.clear", "frames_clear", "handover", "quiet", "inject", "mute", "cancel",
                              "response.cancel", "response.create", "session.update") or kind.startswith("sage."):
                    self.driver.touch()
                    message = command(message)
                elif kind != "stop":
                    continue
                message["received"] = time.monotonic()
                await self.driver.queue.put(message)
                if kind == "stop":
                    return
        except Exception as error:                       # disconnects end the conversation like a stop
            await self.driver.queue.put(dict(type="stop", reason="left" if _gone(error) else f"{type(error).__name__}"))


class SessionDriver:
    """One caller: receives messages, runs sage_realtime.dialogue.Dialogue for
    each second and sends what it returns."""

    def __init__(self, service: Service, transport, hello: dict, client: str):
        self.s, self.transport, self.cfg = service, transport, service.cfg
        transport.driver = self
        self.outcomes = {}
        self.hosted = self.local_events = None
        self.reference = getattr(service, "reference", None)
        # Requested owner. Without a hosted client, "server" resolves to "none".
        self.owner = "server"
        self.units_on = False
        self.cleaned_audio = None
        self.playback_lock = asyncio.Lock()
        self.playback = echo.Playback(24000 if transport.realtime else 16000)
        self.samples = 0
        self.audio_started = False
        self.initial = hello.get("sage", {})
        self.settings_id = hello.get("settings_id")
        self.id = uuid.uuid4().hex[:12]
        self.tail = hello.get("tail") if hello.get("tail") in ("spread", "oneshot") else self.cfg["tail"]
        self.camera = bool(hello.get("camera")) and bool(self.cfg["vision"])
        self.assist = float(hello["assist"]) if hello.get("assist") in (0, 3, 5) else float(self.cfg["assist_bias"])
        self.supervised = bool(self.reference) and hello.get("supervisor", True) is not False
        self.barge = hello.get("barge", True) is not False and bool(self.cfg["barge_in"])
        self.echo = hello.get("echo", True) is not False
        self.voice = hello.get("voice") if hello.get("voice") in service.voices else service.default_voice
        self.record = bool(hello["record"]) if isinstance(hello.get("record"), bool) else bool(self.cfg["record_default"])
        self.trace = service.store.open(self.id, record=self.record, meta=dict(session=self.id, client=client, camera=self.camera, tail=self.tail, assist_bias=self.assist, supervised=self.supervised, barge_in=self.barge, voice=self.voice, echo_guard=self.echo, page=hello.get("page"),
                                                      runtime=service.runtime.details, backend=self.reference.describe() if self.reference else None))
        self.queue: asyncio.Queue = asyncio.Queue(maxsize=4)
        self.tasks: set[asyncio.Task] = set()
        self.last_speech = time.monotonic()
        self.dialogue = None
        limit = self.cfg["max_session_seconds"]
        self.max_seconds = min(limit, int(hello["max_seconds"])) if isinstance(hello.get("max_seconds"), int) and hello["max_seconds"] > 0 else limit
        self.last_activity = time.monotonic()      # a client event that is not audio (keepalive, settings, text...)
        self.idle_warned = False
        config = self.cfg.get("assist") or {}
        careful = config.get("check_thinking", True)
        self.check_thinking = hello["check_thinking"] if isinstance(hello.get("check_thinking"), bool) else careful
        if hello.get("speak") in ("always", "never", "when_addressed") and isinstance(self.initial, dict):
            self.initial = {"speak": hello["speak"], **self.initial}
        self.profile = None
        self.attention_s = None
        self.interrupt_response = True
        self.explicit_names = "names" in hello
        self.names = wake_names(hello.get("names", config.get("names")))
        self.seed: list[tuple[str, str]] = [(str(r), str(t)) for r, t in hello.get("context") or []]   # earlier turns (role, text), e.g. after a reconnect

    def touch(self) -> None:
        """The client did something that is not streaming audio: not idle."""
        self.last_activity = time.monotonic()

    def command_key(self, key, local):
        # Keep the two idempotency spaces disjoint, including after a mode switch.
        if local:
            return "local:" + key
        if self.reference and key.startswith(("local:", "remote:")):
            return "remote:" + key
        return key

    def subscriber_view(self, message, local):
        """Strip private command references from shared conversation events."""
        if not self.reference:
            return message

        def visible(key):
            return key.startswith("local:") == local

        def wire(key):
            return key.removeprefix("local:" if local else "remote:")

        for field in ("source", "sage"):
            meta = message.get(field)
            if isinstance(meta, dict) and "command_id" in meta:
                meta = meta.copy()
                key = meta.pop("command_id")
                if visible(key):
                    meta["command_id"] = wire(key)
                message = dict(message, **{field: meta})
        if message.get("admitted"):
            message = dict(message, admitted=[
                dict(item, id=wire(item["id"])) if item["kind"] == "inject" else item
                for item in message["admitted"] if item["kind"] != "inject" or visible(item["id"])])
        if message.get("shown"):
            message = dict(message, shown=[
                "inject:" + wire(key[7:]) if key.startswith("inject:") else key
                for key in message["shown"] if not key.startswith("inject:") or visible(key[7:])])
        return message

    async def send(self, message, *, local=False, typed=None):
        if message["type"] == "sage.command":
            message.setdefault("input_seq", self.dialogue.input_seq)
            self.outcomes.pop(message["id"], None)
            self.outcomes[message["id"]] = message
            if len(self.outcomes) > 500:
                # Keep outstanding commands addressable until they finish.
                oldest = next(k for k, v in self.outcomes.items() if v["status"] != "queued")
                del self.outcomes[oldest]
        if message["type"] in ("audio", "interrupt"):
            async with self.playback_lock:
                if message["type"] == "audio":
                    self.playback.feed_reference(message["reply_id"], message["samples"])
                else:
                    self.playback.flush()
        self.trace.event("out", message)
        if message["type"] == "sage.command" and self.reference:
            local = message["id"].startswith("local:")
            message = dict(message, id=message["id"].removeprefix("local:" if local else "remote:"))
        if message["type"] in ("error", "sage.command", "frames_cleared"):
            recipient = self.local_events if local else self.transport
            if recipient:
                await recipient.send(message)
            return
        if self.local_events:
            view = self.subscriber_view(message, True)
            if typed is not None:
                view = dict(view, text=typed)
            await self.local_events.send(view)
            if message["type"] == "request" and not self.transport.realtime:
                return  # the hosted client builds the page card from ask_agent
        await self.transport.send(self.subscriber_view(message, False))

    async def receive_local(self, event):
        from .realtime import function_output

        if event["type"] == "conversation.item.create":
            await function_output(self, event["item"])
        else:
            await self.queue.put(dict(command(event), _local=True, received=time.monotonic()))

    async def display(self, message):
        self.trace.event("assist", message)
        if message["type"] != "assist.error" and (not self.transport.realtime or message["type"] == "heard"):
            await self.transport.send(message)

    async def set_hosted(self, enabled, names):
        if self.hosted and not enabled:
            await self.hosted.close()
            self.hosted = self.local_events = None
        if not enabled:
            return
        if self.hosted:
            self.hosted.assist.names = tuple(names)
            return
        from .hosted import Hosted, LocalLink
        from .realtime import LocalEvents

        link = LocalLink(self.receive_local)
        demo = not self.transport.realtime
        self.local_events = LocalEvents(link, self.s, self.id, self.voice, 16000 if demo else 24000)
        self.hosted = Hosted(self.reference, link, self.display, demo=demo, camera=self.camera, names=names,
                             supervised=self.supervised, careful=self.check_thinking, fast_options=self.reference.config.get("fast_check"))

    def _waited(self, received: float) -> float:
        waited = time.monotonic() - received
        self.s.note_wait(waited)
        return waited

    async def settings(self, options, *, local=False, event_id=None):
        receipt = dict(event_id=event_id) if event_id and isinstance(options, dict) and "profile" in options else {}
        d = self.dialogue
        if not isinstance(options, dict):
            options = {"assists": None}
        owner = options.get("assists", self.owner)
        hosting = owner == "server" and self.reference is not None
        permit = options.get("speak", d.permit)
        if self.hosted and owner == "client" and "speak" not in options and permit == "when_addressed":
            permit = "never"
        profile = self.profile
        if "profile" in options:
            try:
                profile = Profile(**options["profile"])
            except (TypeError, ValueError):
                await self.send(dict(type="error", **receipt, code="unsupported_sage_setting", message="Invalid profile"), local=local)
                return
        names = wake_names(profile.names) if profile and not self.explicit_names else self.names
        if isinstance(options.get("names"), list):
            names = wake_names(options["names"])
        attention = options.get("attention_s", self.attention_s)
        interrupt = options.get("interrupt_response", self.interrupt_response)
        units = options.get("units", self.units_on)
        mute = options.get("mute", d.mute)
        if options.get("protocol") not in (None, PROTOCOL):
            await self.send(dict(type="error", **receipt, code="unsupported_sage_setting", message=f"Unsupported protocol {options.get('protocol')!r}; this server speaks sage.2"), local=local)
            return
        audio = options.get("input")
        if ("input" in options and (self.audio_started or not isinstance(audio, dict)
                or audio.keys() - {"echo", "cleaned_audio"} or audio.get("echo") not in ("cancelled", "raw")
                or (not isinstance(audio.get("cleaned_audio", False), bool)
                    and audio["cleaned_audio"] not in ("linear", "aec3"))
                or (audio.get("cleaned_audio") and (audio["echo"] != "raw" or not self.transport.realtime))
                or (audio["echo"] == "raw" and not echo.available()))):
            await self.send(dict(type="error", **receipt, code="unsupported_sage_setting",
                                 message="Choose cancelled or raw before audio. Raw requires the aec extra. Cleaned audio requires raw Realtime input."), local=local)
            return
        if (options.keys() - {"input", "assists", "speak", "units", "mute", "names", "protocol", "profile", "attention_s", "interrupt_response"}
                or not isinstance(interrupt, bool)
                or ("attention_s" in options and (type(attention) not in (int, float) or not 0 <= attention < float("inf")))
                or owner not in ("client", "server") or (self.audio_started and owner != self.owner)
                or permit not in ("always", "never", "when_addressed")
                or (permit == "when_addressed" and not (hosting and self.reference.stt and names))
                or not isinstance(units, bool) or not isinstance(mute, bool)):
            await self.send(dict(type="error", **receipt, code="unsupported_sage_setting", message="Unsupported Sage settings"), local=local)
            return
        if audio:
            try:
                async with self.playback_lock:
                    rate = self.playback.rate
                    self.playback = (echo.EchoCanceller(rate, self.cfg.get("aec_delay_ms", DEFAULTS["aec_delay_ms"]))
                                     if audio["echo"] == "raw" else echo.Playback(rate))
                    self.cleaned_audio = audio.get("cleaned_audio")
            except Exception:
                await self.send(dict(type="error", **receipt, code="unsupported_sage_setting",
                                     message="Could not initialize audio processing."), local=local)
                return
        self.attention_s = attention
        if self.transport.realtime:
            self.interrupt_response = interrupt
            d.session.allow_interruption = interrupt
            d.session.barge_in = d.tail_interrupt = interrupt and self.barge
        self.explicit_names |= isinstance(options.get("names"), list)
        self.owner, self.names, self.profile = owner, names, profile
        if self.reference:
            await self.set_hosted(hosting, names)
            if self.hosted:
                self.hosted.assist.profile = profile
                self.hosted.assist.wake_enabled = permit == "when_addressed"
        self.units_on = units
        events = d.set_mute(mute) if mute != d.mute else []
        for event in events + d.set_permit(permit):
            await self.send(event)
        await self.send_settings(receipt)

    async def send_settings(self, receipt):
        d, profile, attention = self.dialogue, self.profile, self.attention_s
        hosting = self.hosted is not None
        effective = "none" if self.owner == "server" and not hosting else self.owner
        sage = dict(protocol=PROTOCOL, assists=effective, units=self.units_on, speak=d.permit, mute=d.mute, quiet=d.quiet)
        sage["input"] = dict(echo="raw" if isinstance(self.playback, echo.EchoCanceller) else "cancelled")
        if self.cleaned_audio is not None:
            sage["input"]["cleaned_audio"] = self.cleaned_audio
        if self.transport.realtime:
            sage["interrupt_response"] = self.interrupt_response
        if attention is not None or profile:
            sage["attention_s"] = attention if attention is not None else profile.attention_s
        if profile:
            sage["profile_set"] = True
        if hosting:
            sage["hosted_assist"] = True
        await self.send(dict(type="session.updated", **receipt, session=dict(sage=sage)))

    async def start_audio(self, session):
        if self.audio_started:
            return
        self.audio_started = True
        if self.profile and self.profile.tell_model == "seed":
            await self.seed_context(session, profile=self.profile)

    async def note_playback(self, report):
        async with self.playback_lock:
            accepted = self.playback.note_playback(report)
        if accepted:
            self.trace.event("client", report)
            if self.hosted:
                self.hosted.assist.self_speech.note_playback(report)

    async def control(self, message, session):
        from ..dialogue import QUEUE_LIMIT, Wanted

        d, kind = self.dialogue, message["type"]
        local = message.get("_local", False)
        if kind == "playback":
            await self.note_playback(message)
            return
        if kind == "settings":
            await self.settings(message["options"], local=local, event_id=message.get("event_id"))
            return
        if kind == "audio_started":
            await self.start_audio(session)
            if message.get("ready"):
                message["ready"].set()
            return
        if kind == "observe_audio":
            if self.hosted:
                self.hosted.assist.observe_audio(message["raw"])
            return
        if kind == "function_output":
            from .realtime import apply_function_output

            apply_function_output(self, message["item"])
            return
        if kind == "result":
            task_id = message["args"][0]
            if task_id in d.pending:
                d.offer(*message["args"])
            return
        if kind == "stop_reply":
            if d.reply or d.queued() or d._replying():
                for event in d.cancel():
                    await self.send(event)
            return
        if kind == "speak":
            return await self.settings(dict(speak=message.get("permit"), names=message.get("names")))
        key = message.get("event_id")
        if not isinstance(key, str) or not key:
            if kind in ("handover", "quiet", "mute", "cancel", "inject") or (message.get("response_create") and (local or self.owner == "client")):
                return await self.send(dict(type="error", code="missing_event_id", message="A command requires event_id"), local=local)
            key = None
        if key:
            key = self.command_key(key, local)
        if key in self.outcomes:
            return await self.send(self.outcomes[key])

        async def outcome(status, **fields):
            if key:
                await self.send(dict(type="sage.command", id=key, status=status, **fields))

        if kind in ("quiet", "mute") and not isinstance(message.get("on"), bool):
            return await outcome("rejected", reason="invalid_command")
        previous_mode = d.mute, d.quiet
        if kind == "grant":
            held = message.get("held_id")
            if d.quiet or d.mute:
                return await outcome("rejected", reason="muted" if d.mute else "quiet")
            if d.permit == "always":
                return await outcome("rejected", reason="not_needed")
            drops, rejection = d.grant_offer(held)
            for dropped in drops:
                await self.send(dropped)
            if rejection:
                return await outcome("rejected", reason=rejection)
        elif kind in ("handover", "inject"):
            query = message.get("query")
            uid = message.get("utterance_id")
            after = message.get("unless_replied_after")
            ttl = message.get("ttl_ms", 12000) if kind == "handover" else message.get("expires_ms", 600000)
            if (not isinstance(query, str) or not query.strip() or (uid is not None and (not isinstance(uid, str) or not uid))
                    or not isinstance(message.get("unless_replied", False), bool)
                    or not isinstance(message.get("status", "ok"), str)
                    or (after is not None and (not isinstance(after, str) or after not in d.reply_order))
                    or type(ttl) is not int or not 0 <= ttl <= 600000):
                return await outcome("rejected", reason="invalid_command")
            deadline = message["received"] + ttl / 1000
            if kind == "handover":
                if len(d.wanted) >= QUEUE_LIMIT:
                    return await outcome("rejected", reason="queue_full")
                d.wanted.append(Wanted(key, query[:1000], uid, deadline, message.get("unless_replied", False), after, ttl / 1000))
            else:
                content = message.get("content")
                if not isinstance(content, str) or not content.strip():
                    return await outcome("rejected", reason="invalid_command")
                if d.mute:
                    return await outcome("cancelled", reason="muted")
                call = message.get("call_id")
                if call is not None and (not isinstance(call, str) or call not in d.pending):
                    return await outcome("rejected", reason="unknown_call")
                correction = message.get("correction_of")
                if correction is not None and (not isinstance(correction, str) or not correction or not uid):
                    return await outcome("rejected", reason="invalid_command")
                if not d.inject(key, query[:1000], content[:700], message.get("status", "ok"),
                                uid, deadline, call, correction):
                    return await outcome("rejected", reason="queue_full")
            await outcome("queued", utterance_id=uid)
            for event in d.expire():
                await self.send(event)
            return
        elif kind == "cancel":
            target = message.get("target")
            if not isinstance(target, str):
                return await outcome("rejected", reason="not_queued")
            target = self.command_key(target, local)
            previous = self.outcomes.get(target, {})
            call = previous.get("call_id") if previous.get("status") == "applied" else message["target"]
            if d.reply and message["target"] == d.reply["reply_id"]:
                for event in d.cancel("sage_cancel"):
                    await self.send(event)
            elif previous.get("status") == "queued":
                d.revoke(target)
                await self.send(dict(type="sage.command", id=target, status="cancelled"))
            elif call in d.pending:
                handover = d.handovers.get(call)
                d.resolve(call)
                d.authorized.pop(call, None)
                if handover:
                    await self.send(dict(type="sage.command", id=handover.id, status="cancelled", call_id=call))
            else:
                return await outcome("rejected", reason="not_queued")
        elif kind == "quiet":
            d.supervise(quiet=message["on"])
        elif kind == "mute":
            for event in d.set_mute(message["on"]):
                await self.send(event)
        elif kind == "frames_clear":
            held = sum(len(x) for x in session.thinker.segment_images)      # (the second being heard right now keeps its frame)
            tokens = await self.s.on_gpu(session.thinker.forget_frames, 0)
            self.trace.event("frames", dict(type="cleared", in_memory=held, tokens=tokens))
            await self.send(dict(type="frames_cleared", dropped=held, tokens=tokens), local=local)

        elif kind != "keepalive":
            return await outcome("rejected", reason="unknown_command")
        await outcome("applied")
        if previous_mode != (d.mute, d.quiet) and self.transport.realtime:
            await self.send_settings({})

    async def seed_context(self, session, limit: int = 2000, *, profile=None) -> None:
        """Earlier turns (after a reconnect) go into the model's memory as one
        block of text, read while it is held to listening (no reply to it).
        Over `limit` tokens, the oldest turns are left out."""
        turns = [(r, " ".join(t.split())) for r, t in self.seed if t.strip()]
        background = profile.seed_text() if profile else ""
        if not turns and not background:
            return
        enc = session.thinker.encode
        lines = [("You: " if r == "user" else "Me: ") + t for r, t in turns]
        sizes = [len(enc(line + "\n")) for line in lines]
        background_tokens = len(enc(background)) if background else 0
        limit -= background_tokens
        dropped = 0
        while lines and sum(sizes) > limit:
            lines.pop(0), sizes.pop(0)
            dropped += 1
        if dropped:
            await self.send(dict(type="context_trimmed", dropped_items=dropped, kept_items=len(lines), kept_tokens=sum(sizes)))
        if not lines and not background:
            return
        text = background
        if lines:
            text = (background + "\n" if background else "") + "Earlier in this conversation (before a reconnect):\n" + "\n".join(lines)
        if self.hosted:
            self.hosted.assist.observe_context(turns[dropped:])
        step = lambda: self.dialogue.step_g(np.zeros(16000, dtype=np.float32), text=text, hold=True)
        outs = await (self.s.run_step(step) if self.s.batcher is not None else self.s.on_gpu(lambda: self.dialogue.step(np.zeros(16000, dtype=np.float32), text=text, hold=True)))
        self.trace.event("context", dict(type="seeded", items=len(lines), tokens=background_tokens + sum(sizes), units=len(outs)))

    # ---- the loop -----------------------------------------------------------
    async def run(self) -> str:
        from ..dialogue import Dialogue
        from ..engine import Session

        s, cfg = self.s, self.cfg
        if not hasattr(s.runtime.vocoder, "fork") and s.runtime.vocoder.voice != s.voices[self.voice]:
            await s.on_gpu(s.runtime.vocoder.set_voice, s.voices[self.voice])      # original sound stage: one global stream, one conversation
        session = await s.on_gpu(Session, s.runtime, s.prompt, tail=self.tail, assist_bias=self.assist, assist_units=cfg["assist_units"],
                                 assist_after=cfg["assist_after"], assist_min_speech_ms=cfg["assist_min_speech_ms"], barge_in=self.barge, echo_rms=0.015 if self.echo else 0.0,
                                 frame_memory=cfg["frame_memory"], voice=s.voices[self.voice], window=tuple(cfg["context_window"]),
                                 decision=dict(cfg["decision"]) if cfg.get("decision") else None)
        self.dialogue = Dialogue(session, camera=self.camera, immediate_holds=True, tail_interrupt=self.barge, tail_interrupt_rms=cfg["tail_interrupt_rms"],
                                 result_playback_slack=cfg["result_playback_slack"], max_pending_requests=cfg["max_pending_requests"])
        self.dialogue.tail_min_remaining = float(cfg.get("tail_min_remaining_s") or 0.0)
        receiver = None
        reason = "stopped"
        try:
            await self.send(dict(type="ready", session=self.id, input_rate=16000, output_rate=24000, camera=self.camera, tail=self.tail,
                                 max_session_seconds=cfg["max_session_seconds"], runtime=s.runtime.details, backend=self.reference.describe() if self.reference else None))
            await self.settings(self.initial, event_id=self.settings_id)
            if self.reference and self.owner == "server" and not self.hosted:
                await self.settings({})
            await self.seed_context(session)
            self.seed = []
            receiver = asyncio.create_task(self.transport.receive())
            started = time.monotonic()
            while True:
                left = self.max_seconds - (time.monotonic() - started)
                if left <= 0:
                    reason = "time limit"
                    break
                idle = time.monotonic() - max(self.last_speech, self.last_activity)
                if idle > cfg["idle_seconds"]:
                    reason = "idle"
                    break
                warn_at = cfg["idle_seconds"] - min(60.0, cfg["idle_seconds"] / 2)
                if idle > warn_at and not self.idle_warned:
                    self.idle_warned = True
                    await self.send(dict(type="idle_warning", seconds_left=round(cfg["idle_seconds"] - idle)))
                elif idle <= warn_at:
                    self.idle_warned = False
                try:
                    message = await asyncio.wait_for(self.queue.get(), timeout=min(left, 5.0))
                except asyncio.TimeoutError:
                    for event in self.dialogue.expire():
                        await self.send(event)
                    continue
                if message["type"] == "stop":
                    reason = message.get("reason", "stopped")
                    break
                if message["type"] == "seed":
                    self.seed = message["items"]
                    await self.seed_context(session)
                    self.seed = []
                    continue
                for event in self.dialogue.expire():
                    await self.send(event)
                if message["type"] not in ("audio", "text"):
                    await self.control(message, session)
                    continue
                received = message["received"]
                text = None
                if message["type"] == "text":
                    samples, text = np.zeros(16000, dtype=np.float32), message["text"]
                    self.last_speech = time.monotonic()
                else:
                    samples = message["samples"]
                source = "text" if text is not None else "filler" if message.get("filler") else "audio"
                span = None
                if source == "audio":
                    await self.start_audio(session)
                    if not self.transport.realtime:
                        raw = samples
                        samples = self.playback.process(samples, (self.samples, self.samples + len(samples)))
                        if isinstance(self.playback, echo.EchoCanceller):
                            message["levels"] = self.playback.prepare_levels(samples, raw)
                        if self.hosted:
                            self.hosted.assist.observe_audio(samples.astype("<f4", copy=False).tobytes())
                    start = self.samples
                    self.samples += 24000 if self.transport.realtime else 16000
                    span = [start, self.samples]
                async with self.playback_lock:
                    self.dialogue.reported_playing = self.playback.playing
                    self.dialogue.reported_remaining = self.playback.remaining_s
                    reply = self.dialogue.reply
                    self.dialogue.playout_evidence = self.playback.offset_evidence(reply["reply_id"]) if reply else {}
                self.trace.heard(samples)
                self.trace.event("in", dict(type=message["type"], seq=message.get("seq"), queued=message.get("queued"),
                                            has_frame=bool(message.get("frame")), text=message.get("text")))
                frames = []
                if self.camera and message.get("frame"):
                    from PIL import Image

                    jpeg = base64.b64decode(message["frame"])
                    self.trace.saw(self.dialogue.units + 1, jpeg)
                    if self.hosted:
                        self.hosted.assist.observe_frame(jpeg)
                    frames = [Image.open(io.BytesIO(jpeg)).convert("RGB")]
                def timed_step(samples=samples, frames=frames, text=text, seq=message.get("seq")):
                    # waited = from receiving the second to the GPU starting on it (includes
                    # queueing behind other conversations, which happens on the GPU thread)
                    waited = time.monotonic() - received
                    s.note_wait(waited)
                    return self.dialogue.step(samples, frames=frames, text=text, seq=seq, levels=message.get("levels"), waited=waited)

                if s.batcher is not None:
                    outs = await s.run_step(lambda samples=samples, frames=frames, text=text, seq=message.get("seq"): self.dialogue.step_g(
                        samples, frames=frames, text=text, seq=seq, levels=message.get("levels"), waited=self._waited(received)))
                else:
                    outs = await s.on_gpu(timed_step)
                latency = round(time.monotonic() - received, 3)
                for out in outs:
                    if out["type"] == "sage.utterance":
                        out["client_samples"] = span
                    if out["type"] == "unit":
                        gate = out.get("gate") or {}
                        out.update(source=source, client_samples=span, voice_measured=bool(span and "plain_ms" in gate),
                                   voice_ms=round(gate.get("plain_ms", 1000)) if span else 0,
                                   queued_audio_ms=round(self.dialogue.queued() * 1000))
                        out["latency"] = latency              # received -> this second's results ready
                        if out["user_speaking"]:
                            self.last_speech = time.monotonic()
                    typed = text if (out["type"] == "sage.utterance" and out.get("source") == "text"
                                     and out.get("ended_seq") == self.dialogue.input_seq) else None
                    await self.send(out, typed=typed)
        except Exception as error:
            if _gone(error):                    # the page went away while we were sending: a normal end
                reason = "left"
            else:
                reason = f"error: {type(error).__name__}: {error}"[:300]
                print(f"conversation {self.id} ended: {reason}", flush=True)
                try:
                    await self.send(dict(type="error", message="The service hit an internal error and ended this conversation."))
                except Exception:
                    pass
        finally:
            if receiver:
                receiver.cancel()
            for task in list(self.tasks):
                task.cancel()
            try:
                if self.dialogue.reply:
                    await self.send(self.dialogue.finish("cancelled", "session_closed"))
                await self.send(dict(type="bye", reason=reason))
            except BaseException:                     # also a cancelled task (client gone): carry on closing
                pass
            # The session's GPU memory must be freed however the call ended: a cancellation here used
            # to skip close() and leave ~0.4 GB held (21 Dec, a live call), turning the next caller away.
            try:
                if self.hosted:
                    await asyncio.shield(asyncio.wait_for(self.hosted.close(), 2))
            except BaseException:
                pass  # Assist cleanup must never bypass GPU release.
            try:
                await asyncio.shield(s.on_gpu(session.close))
                await asyncio.shield(s.on_gpu(gc.collect))   # (anything still holding the finished session's tensors)
            except BaseException:
                session.close()                       # cancelled again: drop the references here
                gc.collect()
            self.trace.close(reason=reason, units=self.dialogue.units, frames_seen=session.frames_seen)
        return reason


def dump_gpu_holders(min_mb: float = 20.0) -> None:
    """Diagnostics (SIGUSR1): print the large GPU tensors still alive and what refers to them."""
    import torch

    gc.collect()
    print(f"gpu holders: allocated {torch.cuda.memory_allocated() / 2**30:.2f} GiB", flush=True)
    for obj in gc.get_objects():
        try:
            if not (torch.is_tensor(obj) and obj.is_cuda):
                continue
        except Exception:
            continue
        mb = obj.numel() * obj.element_size() / 2**20
        if mb < min_mb:
            continue
        chain = []
        for r in gc.get_referrers(obj)[:4]:
            if isinstance(r, dict):
                owners = [type(o).__name__ for o in gc.get_referrers(r)[:3] if hasattr(o, "__dict__") and getattr(o, "__dict__", None) is r]
                keys = [k for k, v in r.items() if v is obj][:2]
                chain.append(f"dict{keys}<-{owners}")
            else:
                chain.append(type(r).__name__)
        print(f"  {mb:8.1f} MB {tuple(obj.shape)} {obj.dtype} <- {chain}", flush=True)


def create_app(cfg: dict):
    from contextlib import asynccontextmanager

    service = Service(cfg)

    @asynccontextmanager
    async def lifespan(app):
        await service.on_gpu(service.load)

        async def sweeper():
            while True:
                removed = await asyncio.to_thread(service.store.sweep)
                if removed:
                    print(f"expired {len(removed)} recorded session(s)", flush=True)
                await asyncio.sleep(3600)

        task = asyncio.create_task(sweeper())
        print("ready:", json.dumps(service.runtime.details), flush=True)
        yield
        task.cancel()

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    app.state.service = service

    def allowed(token: str | None) -> bool:
        return not cfg["token"] or token == cfg["token"]

    @app.get("/")
    async def index():
        return FileResponse(HERE / "web/index.html", headers={"Cache-Control": "no-store", "Referrer-Policy": "no-referrer"})

    @app.get("/api/health")
    async def health():
        return JSONResponse(await service.health(), headers={"Cache-Control": "no-store"})

    @app.post("/api/precision")
    async def precision(request: Request):
        """Switch the language model between 16 and 8 bits (the page's Settings).
        Allowed when the config enables it and nobody is talking; takes the
        service down while the model reloads (2-4 s on a 5090)."""
        body = await request.json()
        if not service.cfg["precision_switch"]:
            return JSONResponse(dict(ok=False, error="Switching precision is not enabled on this service."), status_code=403)
        if not allowed(access_token(request, body.get("token"))):
            return JSONResponse(dict(ok=False, error="This service needs an access code."), status_code=401)
        bits = body.get("bits")
        if bits not in (8, 16):
            return JSONResponse(dict(ok=False, error="bits must be 8 or 16"), status_code=400)
        if service.runtime is not None and service.runtime.details.get("language_model_bits") == bits:
            return JSONResponse(dict(ok=True, bits=bits, changed=False))
        if service.active or getattr(service, "reloading", False):
            return JSONResponse(dict(ok=False, error="Someone is talking to it right now; try again when the line is free."), status_code=409)
        service.reloading = True
        try:
            print(f"precision: reloading the language model at {bits} bits", flush=True)
            await service.on_gpu(service.reload, bits)
        finally:
            service.reloading = False
        return JSONResponse(dict(ok=True, bits=bits, changed=True))

    @app.websocket("/v1/realtime")
    async def realtime(sock: WebSocket):
        """OpenAI-Realtime-compatible conversations (see realtime.py)."""
        from .realtime import serve_realtime

        client = sock.headers.get("x-forwarded-for") or (sock.client.host if sock.client else "") or "local"
        try:
            await serve_realtime(service, sock, client, allowed)
        except Exception:
            import traceback

            print("realtime conversation failed:", traceback.format_exc(limit=6), flush=True)
        try:
            await sock.close()
        except Exception:
            pass

    @app.websocket("/ws")
    async def ws(sock: WebSocket):
        await accept_socket(sock)
        client = sock.headers.get("x-forwarded-for") or (sock.client.host if sock.client else "") or "local"
        try:
            if not allowed(access_token(sock)):
                await sock.send_text(json.dumps(dict(type="error", seq=1, message="This service needs an access code.")))
                return await sock.close(code=1008)
            if service.runtime is None:
                await sock.send_text(json.dumps(dict(type="error", seq=1, message="The service is still starting.")))
                return await sock.close(code=1013)
            with reservation(service, uuid.uuid4().hex) as (admit, why):
                if not admit:
                    await sock.send_text(json.dumps(dict(type="busy", seq=1, reason=why)))
                    return await sock.close(code=1013)
                hello = json.loads(await asyncio.wait_for(sock.receive_text(), timeout=10))
                conversation = SessionDriver(service, DemoAdapter(sock), hello if hello.get("type") == "hello" else {}, client)
                service.served += 1
                await conversation.run()
        except Exception:
            import traceback

            print("conversation failed:", traceback.format_exc(limit=6), flush=True)
        try:
            await sock.close()
        except Exception:
            pass

    app.mount("/static", StaticFiles(directory=str(HERE / "web")), name="static")
    return app


def main() -> None:
    import uvicorn
    import logging

    for name in ("uvicorn.access", "uvicorn.error"):
        logging.getLogger(name).addFilter(RedactTokens())

    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--uds")
    ap.add_argument("--port", type=int)
    args = ap.parse_args()
    cfg = dict(DEFAULTS)
    given = json.loads(Path(args.config).read_text())
    cfg.update(given)
    unknown = set(given) - set(DEFAULTS)
    if unknown:
        details = [f"{key} -> {REPLACEMENTS[key]}" if key in REPLACEMENTS else key for key in sorted(unknown)]
        raise SystemExit("unknown settings: " + ", ".join(details))
    # Precision and seats can also be chosen from the environment (the demo's .env):
    # SAGE_BITS=8 (language model in 8 bits: ~5 conversations on a 32 GB card instead of 3,
    # and fits a 24 GB card) and SAGE_MAX_CONVERSATIONS=N (the ceiling; the memory and load
    # checks may admit fewer).
    for key, env, kind in (("bits", "SAGE_BITS", int), ("max_conversations", "SAGE_MAX_CONVERSATIONS", int)):
        value = os.environ.get(env, "").strip()
        if value:
            cfg[key] = kind(value)
    if cfg["bits"] not in (8, 16):
        raise SystemExit("bits must be 8 or 16")
    if cfg["weights"]:
        w = Path(cfg["weights"])
        cfg["checkpoint"] = cfg["checkpoint"] or str(w / "checkpoint")
        cfg["sound"] = cfg["sound"] or str(w / "sound")
        cfg["vad_model"] = cfg["vad_model"] or str(w / "vad/silero_vad.onnx")
        if not cfg["voices"]:
            cfg["voices"] = {p.stem: str(p) for p in sorted((w / "voices").glob("*.safetensors"))}
        cfg["voice"] = cfg["voice"] or next(iter(cfg["voices"].values()), None)
    for key in ("checkpoint", "voice", "vad_model"):
        if not cfg[key]:
            raise SystemExit(f"setting '{key}' is required")
    app = create_app(cfg)
    import signal
    signal.signal(signal.SIGUSR1, lambda *_: dump_gpu_holders())   # diagnostics: kill -USR1 <pid>
    uds = args.uds or cfg["uds"]
    if uds:
        Path(uds).unlink(missing_ok=True)
        uvicorn.run(app, uds=uds, ws_max_size=2**21, log_level="warning")
    else:
        uvicorn.run(app, host=cfg["host"], port=args.port or cfg["port"], ws_max_size=2**21, log_level="warning")


if __name__ == "__main__":
    main()
