"""The runtime: models loaded once, and one Session per conversation.

    rt = Runtime.load(checkpoint_dir, voice_wav=..., vad_model=...)
    s = Session(rt, system_prompt)
    unit = s.step(one_second_of_audio, frames=[...], results=[...])
    # unit.action, unit.text, unit.query, unit.audio, ...

Nothing here imports the original model code or the original demo server.
Weights come straight from safetensors files: the checkpoint's shards, our
sound-stage files (flow + vocoder) and a voice pack. (A .wav voice switches to
the ORIGINAL sound stage — comparison runs only, inside the sandbox.)

Several conversations per Runtime: each Session has its own language-model
cache, listener state and sound stream; the weights are shared.
"""
from __future__ import annotations

import json
import random
import re
import time
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from .config import Policy
from .interruption import InterruptionPolicy
from .results import ReadyResult, ResultInbox
from .routing import SpokenRequestRouter
from .speech_tokens import SpeechTokenConfig, SpeechTokenModel
from .thinker import SpokenToken, Thinker
from .weights import Checkpoint

RATE_IN, RATE_OUT = 16000, 24000
MAX_CONTEXT_FOR_VIDEO = 30000            # tokens; beyond this, frames are not looked at


def punctuation_only(piece: str) -> bool:
    piece = piece.strip()
    return bool(piece) and all(unicodedata.category(c).startswith("P") for c in piece)


def closing_options(text: str, piece: str, end_floor: float, word_end_floor: float | None,
                    price_repetition_penalty: float | None) -> dict:
    """Sampling overrides shared by the closing chunk and its continuations."""
    if word_end_floor and any(c.isalpha() for c in piece):
        return dict(end_floor=max(end_floor, word_end_floor))
    # A repeated currency word can occur *before* the fractional amount.
    # Discourage repetition without stopping at the boundary and losing cents.
    if price_repetition_penalty and punctuation_only(piece) and re.search(r"[£$€]\d+\.\d{2}[^\w]*$", text):
        return dict(repetition_penalty=price_repetition_penalty)
    return {}


@dataclass
class Unit:
    """What happened in one second."""
    index: int
    action: str                           # "listen" | "speak" | "delegate"
    text: str = ""                        # words spoken in this unit
    end_of_turn: bool = False             # the reply's TEXT is complete
    query: str | None = None              # a request for the backend
    audio: np.ndarray | None = None       # float32 at 24 kHz
    speech_done: bool = True              # no speech of this reply is still to come
    interrupted: bool = False             # the model gave way to the user mid-reply
    user_speaking: bool = False
    frames: int = 0
    released: list[str] = field(default_factory=list)      # task ids of results shown to the model
    scores: dict = field(default_factory=dict)
    speech_tokens: int = 0
    context_tokens: int = 0
    forgotten_tokens: int = 0
    seconds: dict = field(default_factory=dict)             # gate / listen / see / think / speak / total
    gate: dict = field(default_factory=dict)                # the speech detector's evidence for this second
    speech: list = field(default_factory=list)              # one record per chunk of speech tokens generated in this unit
    previous_reply_ended: bool = False                    # close it before attributing this unit
    forced: str | None = None                               # "listen" / "delegate" when the choice was made for the model


class Runtime:
    def __init__(self):
        self.llm = self.listener = self.speaker = self.viewer = self.vocoder = self.gate = None
        self.tokenizer_file = ""
        self.details: dict = {}

    @classmethod
    def load(cls, checkpoint: str, *, voice_wav: str, vad_model: str, bits: int = 16, vision: bool = True,
             token2wav_dir: str | None = None, device: str = "cuda", sound: str | None = None,
             sound_cache: str = "float32") -> "Runtime":
        """voice_wav: a voice pack (.safetensors, made by tools/make_voice_pack.py)
        for our own sound stage, or a .wav for the original one.
        sound: folder with flow.safetensors + hift.safetensors (our sound stage;
        default <checkpoint>/../sound, or ../sage-converted); "original" = stepaudio2 (needs
        the no-network sandbox)."""
        from safetensors.torch import load_file

        import sage_realtime
        from .audio import AudioEncoder, Listener
        from .gate import InputGate
        from .llm import MATRICES, LanguageModel, LLMConfig

        started = time.monotonic()
        rt = cls()
        ckpt = Checkpoint(checkpoint)
        names = dict(q="self_attn.q_proj", k="self_attn.k_proj", v="self_attn.v_proj", o="self_attn.o_proj",
                     gate="mlp.gate_proj", up="mlp.up_proj", down="mlp.down_proj")
        llm_cfg = LLMConfig.from_checkpoint(ckpt.config)
        if bits == 8:
            # Make the 8-bit matrices one at a time; the full-precision ones never sit on the GPU together.
            from .qkernels import quantize_rows

            weights = ckpt.load("llm.", device="cpu")
            pre = {}
            with torch.inference_mode():
                for i in range(llm_cfg.layers):
                    for m in MATRICES:
                        pre[(i, m)] = quantize_rows(weights.pop(f"model.layers.{i}.{names[m]}.weight").to(device))
            weights = {k: v.to(device) for k, v in weights.items()}
            rt.llm = LanguageModel(weights, llm_cfg, prequantized=pre)
        elif bits == 16:
            rt.llm = LanguageModel(ckpt.load("llm.", device=device), llm_cfg)
        else:
            raise ValueError("bits must be 16 or 8")
        filters = load_file(str(Path(sage_realtime.__file__).parent / "assets/mel_filters_80.safetensors"))["mel_filters"]
        rt.listener = Listener(AudioEncoder(ckpt.load("apm.", device=device), ckpt.load("audio_projection_layer.", device=device)), filters)
        rt.speaker = SpeechTokenModel(ckpt.load("tts.", device=device), SpeechTokenConfig.from_checkpoint(ckpt.config))
        if vision:
            from .vision import VisionConfig, VisionEncoder

            rt.viewer = VisionEncoder(ckpt.load("vpm.", device=device), ckpt.load("resampler.", device=device), VisionConfig.from_checkpoint(ckpt.config))
        own = str(voice_wav).endswith(".safetensors") and sound != "original"
        if own:
            from .sound import OwnVocoder

            folder = Path(checkpoint).parent
            rt.vocoder = OwnVocoder(sound or str(folder / "sound" if (folder / "sound").is_dir() else folder / "sage-converted"), device,
                                    cache_dtype=getattr(torch, sound_cache))
        else:
            try:
                from .original_vocoder import OriginalVocoder     # imports the original: comparison runs only
            except ImportError:
                raise SystemExit("the voice must be a voice pack (.safetensors); make one with tools/make_voice_pack.py") from None

            rt.vocoder = OriginalVocoder(token2wav_dir or str(Path(checkpoint) / "assets/token2wav"))
        rt.vocoder.set_voice(voice_wav)
        rt.gate = InputGate(vad_model)
        rt.tokenizer_file = str(Path(checkpoint) / "tokenizer.json")
        torch.cuda.synchronize(device)
        rt.details = dict(
            checkpoint=str(checkpoint), language_model_bits=bits, vision=bool(vision), voice=str(voice_wav),
            gpu=torch.cuda.get_device_name(device), load_seconds=round(time.monotonic() - started, 1),
            allocated_gib=round(torch.cuda.memory_allocated(device) / 2**30, 2),
            ours=["input gate", "audio encoder", "language model", "conversation loop", "speech-token model", "vision", "speech scheduling"]
            + (["token-to-waveform"] if own else []),
            original=[] if own else ["token-to-waveform (stepaudio2)"],
        )
        return rt


class SessionOperations:
    """Conversation state shared by sessions with different step implementations."""

    def __init__(self, rt, thinker, *, inbox=None, use_gate=True, barge_in=True, echo_rms=None,
                 policy=Policy(), echo_guard=True, interruption=None):
        self.use_gate, self.barge_in = use_gate, barge_in
        self.policy = policy
        self.interruption = interruption or InterruptionPolicy(policy)
        threshold = policy.echo_guard_rms if echo_rms is None else echo_rms
        self.echo_guard_rms = threshold if echo_guard else 0.
        self.rt, self.thinker = rt, thinker
        self._inbox = inbox if inbox is not None else ResultInbox()
        self._tail_open = False
        self._speech_open = False  # voiced without end_of_turn, even across a cache restart

    @property
    def turn_ended(self) -> bool:
        return self.thinker.turn_ended

    @property
    def tail_open(self) -> bool:
        return self._tail_open

    @property
    def generating(self) -> bool:
        return not self.turn_ended or self.tail_open or self._speech_open

    def configure_interruption(self, *, allowed, barge_in):
        self.allow_interruption, self.barge_in = allowed, barge_in

    def count_tokens(self, text: str) -> int:
        return len(self.thinker.encode(text))

    def clear_frames(self) -> tuple[int, int]:
        """Return dropped frames and tokens, retaining the current second."""
        held = sum(map(len, self.thinker.segment_images))
        return held, self.thinker.forget_frames(0)

    def result_count(self) -> int:
        return len(self._inbox.ready)

    def take_results(self) -> list[ReadyResult]:
        results = self._inbox.ready.copy()
        self._inbox.ready.clear()
        return results

    def discard_result(self, key: str) -> None:
        self._inbox.ready[:] = [r for r in self._inbox.ready if r.task_id != key]

    def drive(self, steps):
        from .thinker import drive

        return drive(steps, self.rt.llm)

    def release_results(self, results, speaking):
        for r in results:
            if r.ready_unit is None:
                r.ready_unit = self.index
            self._inbox.put(r)
        return self._inbox.release(self.index, user_speaking=speaking,
                                   reply_in_progress=self.generating)

    def gate_input(self, waveform, playing, near_end=None):
        gated = self.rt.gate(waveform) if self.use_gate else None
        return self.interruption.gate(waveform, gated, playing=playing, near_end=near_end,
                                      generating=self.generating, barge_in=self.barge_in,
                                      echo_guard_rms=self.echo_guard_rms)


class Session(SessionOperations):
    def __init__(self, rt: Runtime, system_prompt: str, *, admission: str = "after-reply", window: tuple[int, int] = (8000, 5000),
                 video_window: tuple[int, int] = (16000, 12000), speech_seed: int | None = None, seed: int | None = None,
                 tail: str = "spread", speech_end_floor: float = 0.15, assist_bias: float = 0.0, assist_units: int = 3, assist_after: int = 1, assist_min_speech_ms: int = 0,
                 echo_rms: float | None = None, policy: Policy = Policy(), echo_guard: bool = True, barge_in: bool = True,
                 interruption: InterruptionPolicy | None = None, frames_when: str = "always", route_spoken_requests: bool = True, use_gate: bool = True,
                 max_speak_tokens: int = 20, max_query_tokens: int = 256, final_max_tokens: int = 128, fade_end_ms: float = 40.0,
                 add_timestamps: bool = False, allow_interruption: bool = True, decision: dict | None = None,
                 frame_memory: int | None = None, voice: str | None = None, strong_boundary_eos: float = 0.99,
                 word_end_floor: float | None = None, price_repetition_penalty: float | None = None):
        """tail: what to do with the speech that is still to come when a reply's
             text is complete — "oneshot": generate all of it in that unit (up
             to final_max_tokens; what the original demo does), "spread": keep
             to one second's worth per unit and carry on in the next units.
        barge_in: the listener's voice stops a reply. Live, this model never
             gave way mid-sentence by itself; so when clear speech (loud enough
             and found by the detector without amplification) arrives while a
             reply is being spoken, the reply is ended here.
        frames_when: which camera frames the model is shown — "always" (one
             per second, as received) or "speech" (only in seconds where the
             listener is speaking, and the one after). The model's voice
             conversation training had no video in it, and its video training
             taught it to stay quiet and watch; a steady stream of frames
             makes it passive.
        assist_bias / assist_units: turn-taking help. When the listener has
             just stopped speaking and has had no reply yet, the model's score
             for "speak" is raised by assist_bias for assist_units silent
             seconds, starting with the assist_after-th one, provided what was
             heard contained at least assist_min_speech_ms of continuous
             speech (a click or a cough is not a turn). 0 = off.
        frame_memory: camera frames kept in memory (the newest N; older ones
             are removed from the context, the sound of those seconds stays).
             With it the camera uses the same memory limit as voice ("window").
             None = keep every frame and enlarge the limit to video_window.
        decision: how the model's choices are drawn — keyword arguments for
             Thinker (decode, temperature, top_k, top_p, listen_scale,
             listen_top_k). Default: greedy, as the released demo.
        speech_end_floor: the speech model may only end a reply's speech when
             it rates "end" at least this likely (see SpeechTokenModel.generate).
        strong_boundary_eos: a punctuation-only ending after earlier speech can
             end at the one-second boundary at this probability. 0 disables it.
        word_end_floor: optional higher EOS floor for closing pieces containing
             letters, including their tails (e.g. 0.4).
        price_repetition_penalty: override the speech-token repetition penalty
             (normally 1.05) for punctuation closing a decimal price (e.g. 1.1).
             Both overrides are experimental. None or 0 disables each."""
        assert tail in ("oneshot", "spread")
        self.strong_boundary_eos = strong_boundary_eos
        self.word_end_floor = word_end_floor
        self.price_repetition_penalty = price_repetition_penalty
        self.tail, self.speech_end_floor = tail, speech_end_floor
        self.assist_bias, self.assist_units, self.frames_when = assist_bias, assist_units, frames_when
        self.assist_after, self.assist_min_speech_ms, self.heard_ms = assist_after, assist_min_speech_ms, 0.0
        self.since_user, self.awaiting = 10**6, False       # silent seconds since the listener spoke; spoke and not answered yet
        self.final_max_tokens, self.allow_interruption = final_max_tokens, allow_interruption
        # A reply's speech can stop mid-sound: stopped by a cap (speech ceiling, final_max_tokens), or
        # ending in a last piece of a few tokens rendered on its own (the closing chunk hit its
        # per-second limit just before the model's end). Its last few ms are faded out so it does not
        # end in a click; a reply that ends naturally is already silent there. 0 = off (as the original).
        self.fade_end_ms = fade_end_ms
        self.window, self.video_window = window, video_window
        self.speech_seed = speech_seed
        # Each conversation samples its speech from its own random stream, so that
        # conversations batched together do not take each other's random numbers.
        self.speech_rng = torch.Generator(device=rt.llm.device)
        if speech_seed is None:
            self.speech_rng.seed()
        with torch.inference_mode():
            if seed is not None:
                random.seed(seed)
                np.random.seed(seed)
                torch.manual_seed(seed)
                torch.cuda.manual_seed_all(seed)
            thinker = Thinker(rt.llm, rt.tokenizer_file, exact=False, max_speak_tokens=max_speak_tokens, max_query_tokens=max_query_tokens,
                              add_timestamps=add_timestamps, window_high=window[0], window_low=window[1], seed=seed, **(decision or {}))
            super().__init__(rt, thinker, inbox=ResultInbox(policy=admission), use_gate=use_gate,
                             barge_in=barge_in, echo_rms=echo_rms, policy=policy, echo_guard=echo_guard,
                             interruption=interruption)
            self.thinker.start(system_prompt)
            self.frame_memory = frame_memory
            self.thinker.keep_frames = frame_memory
            # Per-conversation state; the weights are shared. The original sound
            # stage has one global stream, so with it there is one conversation at a time.
            self.listener = rt.listener.fork()
            self.vocoder = rt.vocoder.fork() if hasattr(rt.vocoder, "fork") else rt.vocoder
            voice = voice or rt.vocoder.voice
            if getattr(self.vocoder, "voice", None) != voice:
                self.vocoder.set_voice(voice)
            elif self.vocoder is rt.vocoder:
                self.vocoder.reset()
            from .waveform import SpeechRenderer

            self.renderer = SpeechRenderer(self.vocoder)
            self.renderer.new_turn()
            self.speech_cache = rt.speaker.new_cache()
            torch.cuda.synchronize()
        self.router = SpokenRequestRouter() if route_spoken_requests else None
        self.held: list[SpokenToken] = []         # words held back while they might be a spoken request
        self.speech_position = 0                  # positions since the last speech cache reset
        self.speech_calls = 0
        self.tail_strong_eos = 0.0
        self.tail_tokens: list[int] = []          # the closing chunk's speech tokens so far
        self.reply_text = ""                      # words of the reply being spoken, and the speech tokens made for it:
        self.reply_tokens = 0                     # together they bound how long its speech may run on
        self.index = 0
        self.frames_seen = 0
        self.chunk_log: list[dict] = []

    # ---- one second ---------------------------------------------------------
    def step(self, *args, **kwargs) -> "Unit":
        """One second, run directly (see step_g)."""
        return self.drive(self.step_g(*args, **kwargs))

    def warm_up_g(self):
        """Advance only the listener and thinker, without consuming an input unit."""
        with torch.inference_mode():
            embeds = self.listener.hear(np.zeros(16000, dtype=np.float32))
            if embeds is None:
                raise RuntimeError("the audio front end produced no frames for warm-up")
            yield from self.thinker.hear_g(embeds)
            yield from self.thinker.act_g(force="listen")

    def step_g(self, waveform: np.ndarray, *, frames=(), results=(), text: str | None = None, interrupt: bool = False, playing: bool = False, near_end: bool | None = None,
             hold: bool = False, ask: str | None = None, before_release=None, allow_result=False, reply_now: bool = False) -> Unit:
        """waveform: one second, float32 at 16 kHz. frames: PIL images seen
        during it. results: ReadyResult objects that became available.
        interrupt: the server decided the user cut the reply off.
        hold: stay silent this second whatever was heard (quiet mode).
        before_release: revoke stale results after speech detection, before admission.
        allow_result: lift hold if an authorized answer was admitted.
        ask: a request the supervisor wants sent to the backend; issued as the
        model's own delegation as soon as it is not in the middle of a reply
        (check unit.query to see whether it went out in this unit).
        playing: reply audio is (or was a moment ago) coming out of the
        listener's loudspeaker. Quiet speech heard then is taken to be the
        model's own voice leaking back into the microphone, not the listener:
        left in, the model answers its own echo (seen live: "I'm still here"
        repeated until told to stop)."""
        rt, thinker = self.rt, self.thinker
        t0 = time.monotonic()
        seconds = {}
        self.phase = {}
        self.chunk_log = []
        with torch.inference_mode():
            self.index += 1
            chunk, evidence, speaking, barged = self.gate_input(waveform, playing, near_end)
            seconds["gate"] = time.monotonic() - t0
            if interrupt or barged or (hold and self.generating):
                yield from thinker.close_interrupted_turn_g()
                self._reset_speech()
            if before_release:
                before_release(speaking)
            released = self.release_results(results, speaking)
            # Admission precedes act_g. Keep an unfinished spoken unit protected
            # even if the thinker is already idle. A forced (or immediate)
            # release must terminate the old turn before writing the envelope.
            previous_reply_ended = self._speech_open and thinker.turn_ended
            if released and self.generating:
                previous_reply_ended = True
                yield from thinker.close_interrupted_turn_g()
                self._reset_speech()
            elif previous_reply_ended:
                self._reset_speech()
            if allow_result and released:
                hold = False   # Dialogue has permission for this result
            for r in released:
                yield from thinker.inject_g(r.text())
            if text:
                yield from thinker.read_text_g(text)
            t = time.monotonic()
            embeds = self.listener.hear(chunk)
            if embeds is None:
                raise RuntimeError("the audio front end produced no frames for this unit")
            seconds["listen"] = time.monotonic() - t
            t = time.monotonic()
            images = []
            wanted = self.frames_when == "always" or speaking or self.since_user < 1
            if frames and wanted and rt.viewer is not None and thinker.cache.length <= MAX_CONTEXT_FOR_VIDEO:
                images = [rt.viewer.see(f) for f in frames]
                self.frames_seen += len(images)
                if self.frame_memory is None and thinker.window_high and thinker.window_high < self.video_window[0]:
                    thinker.window_high, thinker.window_low = self.video_window      # a frame is ~66 tokens: keep more
            seconds["see"] = time.monotonic() - t
            t = time.monotonic()
            yield from thinker.hear_g(embeds, images)
            if speaking:
                self.heard_ms = max(self.heard_ms if self.since_user == 0 else 0.0, float(evidence.get("longest_ms", 1000)))
                self.since_user, self.awaiting = 0, True
            else:
                self.since_user += 1
            bias = self.assist_bias if (self.awaiting and not speaking and thinker.turn_ended and not self.tail_open
                                        and self.heard_ms >= self.assist_min_speech_ms
                                        and self.assist_after <= self.since_user < self.assist_after + self.assist_units) else 0.0
            force = None
            if thinker.turn_ended and not self.tail_open:
                force = "delegate" if ask else ("listen" if hold else None)
                # A granted reply (speak permission given for one reply): once the listener has stopped
                # talking, the model answers now instead of waiting to want to — the wish it had while
                # held has usually passed by the time a client's grant arrives (21 Dec, meeting mode).
                if force is None and reply_now and not speaking:
                    force = "reply"
            result = yield from thinker.act_g(allow_interruption=self.allow_interruption, speak_bias=0.0 if force else bias, force=force, query=ask)
            if result.action in ("speak", "delegate") and not result.is_listen:
                self.awaiting = False
            torch.cuda.synchronize()
            seconds["think"] = time.monotonic() - t
            self._inbox.observe(self.index, user_speaking=speaking, reply_finished=(result.action == "speak" and result.end_of_turn))
            unit = Unit(index=self.index, action=result.action, text="", end_of_turn=bool(result.end_of_turn), user_speaking=speaking,
                        frames=len(images), released=[r.task_id for r in released], scores=dict(result.action_scores),
                        previous_reply_ended=previous_reply_ended,
                        interrupted=bool(result.speech_interrupted) or barged, gate=dict(evidence, assist=bias) if bias else evidence,
                        forced="barge-in" if barged and not force else force)
            if result.speech_interrupted:
                self._reset_speech()
            t = time.monotonic()
            spoken: list[SpokenToken] = []
            voiced = False                                  # is there a speech step to run for this unit?
            if result.action == "delegate":
                unit.query = json.loads(result.text).get("query", "")
                if self.router is not None:
                    self.router.reset()
                self.held = []
            elif result.action == "speak" and not result.is_listen:
                spoken, voiced = self._route(result, unit)
            elif self.router is not None:
                self.router.reset()
                self.held = []
            if voiced:
                if self.tail_open:
                    yield from self._finish_tail(unit)      # an older reply's speech is still open: finish it first
                unit.text = thinker.decode_text([s.token_id for s in spoken])
                yield from self._speak(spoken, result.end_of_turn, unit)
            elif self.tail_open:
                yield from self._continue_tail(unit)
            elif self._speech_open and (thinker.turn_ended or result.action == "delegate"):
                self._reset_speech()
            torch.cuda.synchronize()
            seconds["speak"] = time.monotonic() - t
            for k, v in self.phase.items():                 # speak = speech tokens + rendering (+ a little routing)
                seconds[k] = v
        unit.speech_done = not self._speech_open and not self.tail_open and (thinker.turn_ended or unit.action != "speak")
        unit.context_tokens, unit.forgotten_tokens = thinker.cache.length, thinker.forgotten_tokens
        unit.speech = list(self.chunk_log)
        seconds["total"] = time.monotonic() - t0
        unit.seconds = {k: round(v, 4) for k, v in seconds.items()}
        return unit

    # ---- spoken requests ------------------------------------------------------
    def _route(self, result, unit: Unit) -> tuple[list[SpokenToken], bool]:
        """(words of this unit that should really be spoken, whether to run
        the speech step). A reply that starts with a spoken request
        ({"query": ...} as text) is turned into a request; while that is still
        undecided the words are held back."""
        if self.router is None:
            return list(result.spoken), True
        routed = self.router.route("speak", result.text, bool(result.end_of_turn))
        tokens = self.held + list(result.spoken)
        if routed.action == "hold":
            self.held = [] if routed.end_of_turn else tokens          # a broken request at the end of a reply is dropped
            unit.action = "listen"
            return [], False
        self.held = []
        if routed.action == "delegate":
            unit.query = routed.query
            # The words after the request are ordinary speech: find where the request ends.
            ids = [s.token_id for s in tokens]
            cut = len(ids)
            for k in range(1, len(ids) + 1):
                try:
                    value, _ = json.JSONDecoder().raw_decode(self.thinker.decode_text(ids[:k]).lstrip())
                except json.JSONDecodeError:
                    continue
                if isinstance(value, dict) and "query" in value:
                    cut = k
                    break
            rest = tokens[cut:]
            if not rest and (not result.end_of_turn or self.speech_position == 0):
                unit.action = "delegate"                      # nothing to say (yet): a plain request
                return [], False
            return rest, True
        return tokens, True

    # ---- speech ---------------------------------------------------------------
    def _reset_speech(self) -> None:
        """An unfinished reply is abandoned: the speech model starts afresh and
        speech tokens not yet rendered are discarded."""
        self._speech_open = False
        if self.router is not None:
            self.router.reset()
        self.held = []
        self._reset_context()

    def _reset_context(self):
        self.speech_cache.length = self.speech_cache.position = 0
        self.speech_position = 0
        self._tail_open, self.tail_tokens = False, []
        self.renderer.new_turn()

    def _render(self, tokens, **how):
        t = time.monotonic()
        wave = self.renderer.render(tokens, **how)
        torch.cuda.synchronize()
        self.phase["render"] = self.phase.get("render", 0.0) + time.monotonic() - t
        return wave

    def _tokens(self, condition, max_new: int, min_new: int, **how):  # generator: yields speech-model requests
        t_tokens = time.monotonic()
        speaker = self.rt.speaker
        kwargs = dict(max_new=max_new, min_new=min_new, end_floor=self.speech_end_floor)
        kwargs.update(how)
        if self.speech_seed is not None:
            # (the same numbers the original drew after torch.cuda.manual_seed(seed + call))
            self.speech_rng.manual_seed(self.speech_seed + self.speech_calls)
        chunk = yield from speaker.generate_g(condition, self.speech_cache, generator=self.speech_rng, **kwargs)
        self.speech_calls += 1
        torch.cuda.synchronize()
        self.phase["tokens"] = self.phase.get("tokens", 0.0) + time.monotonic() - t_tokens
        rows = 0 if condition is None else int(condition.shape[0])
        self.speech_position += rows + len(chunk.tokens)
        self.chunk_log.append(dict(condition_rows=rows, tokens=len(chunk.tokens), ended=chunk.reached_eos,
                                   max_new=max_new, speech_position=self.speech_position, **chunk.extra))
        return chunk

    def _speak(self, spoken: list[SpokenToken], end_of_turn: bool, unit: Unit) -> None:
        speaker = self.rt.speaker
        condition = speaker.condition([s.token_id for s in spoken], [s.hidden for s in spoken])
        limit = self.policy.speech_context_limit
        maximum = self.policy.speech_context_max
        # Reserve the entire closing budget, including spread tails. A tail
        # has no new text condition with which to start a fresh cache.
        budget = max(26, self.final_max_tokens) if end_of_turn else 26
        restart = bool(limit and self.speech_position and
                       self.speech_position + condition.shape[0] + budget > maximum)
        if restart:
            # Drain vocoder look-ahead before new_turn resets the stream and
            # seeds its silence lead-in. Audio already emitted stays in order.
            self._emit(unit, self._fade(self._render([], last=True, flush=False)))
            self._reset_context()
        if not self._speech_open:
            self.reply_text, self.reply_tokens = "", 0
        piece = self.thinker.decode_text([s.token_id for s in spoken])
        self.reply_text += piece
        max_new = min_new = 26
        flush = False
        if end_of_turn:
            min_new = 0
        if self.speech_position == 0:                    # start of a reply: let the first piece be short
            min_new = 0
            flush = True
        # The reply's last chunk ("closing") runs until the model says the words are done; in "spread"
        # mode a second's worth per unit, in "oneshot" all in this unit. speech_end_floor == 0 keeps the
        # original's behaviour (stop at the first "end", at most final_max_tokens) for comparisons.
        closing = end_of_turn and self.speech_end_floor > 0
        if end_of_turn and self.tail == "oneshot":
            max_new = max(max_new, self.final_max_tokens)
        if limit:
            room = maximum - self.speech_position - condition.shape[0]
            if room <= 0:
                raise ValueError("speech_context_max must fit a text condition and speech tokens")
            max_new = min(max_new, room)
            min_new = min(min_new, max_new)
        strong = self.strong_boundary_eos if closing and self.speech_position > 0 and punctuation_only(piece) else 0.0
        options = closing_options(self.reply_text, piece, self.speech_end_floor, self.word_end_floor,
                                  self.price_repetition_penalty) if closing else {}
        chunk = yield from self._tokens(condition, max_new, min_new, closing=closing, allow_strong_boundary_eos=strong, **options)
        unit.speech_tokens += len(chunk.tokens)
        self.reply_tokens += len(chunk.tokens)
        self._speech_open = not end_of_turn
        full = bool(limit and self.speech_position >= maximum)
        finished = end_of_turn and self._log_stop(chunk.reached_eos, legacy=not closing, context_full=full)
        boundary = piece.rstrip().endswith((".", "!", "?")) or piece.rstrip(" \t").endswith("\n\n")
        split = not end_of_turn and (full or (limit > 0 and self.speech_position > limit and boundary))
        if restart or split:
            self.chunk_log[-1]["speech_restart"] = True
        # last drains all buffered speech before resetting the vocoder.
        # Keep the reply's text and token totals for its eventual stop check.
        wave = self._render(chunk.tokens, last=finished or split, flush=flush)
        self._emit(unit, self._fade(wave) if finished or split else wave)
        if finished or split:
            self._reset_context()
        elif end_of_turn:
            self._tail_open, self.tail_tokens = True, list(chunk.tokens)
            self.tail_strong_eos = strong
            self.tail_options = options

    def _continue_tail(self, unit: Unit, budget: int = 25) -> None:
        """The reply's words are all out but its speech is not finished: carry
        the closing chunk on for one more second's worth."""
        budget = max(1, min(budget, self.final_max_tokens - len(self.tail_tokens), self._speech_ceiling() - self.reply_tokens))
        if self.policy.speech_context_limit:
            budget = min(budget, self.policy.speech_context_max - self.speech_position)
        chunk = yield from self._tokens(None, budget, 0, closing=True, carry=self.tail_tokens[-16:], offset=len(self.tail_tokens),
                                        allow_strong_boundary_eos=self.tail_strong_eos, **self.tail_options)
        unit.speech_tokens += len(chunk.tokens)
        self.tail_tokens += chunk.tokens
        self.reply_tokens += len(chunk.tokens)
        full = bool(self.policy.speech_context_limit and self.speech_position >= self.policy.speech_context_max)
        finished = self._log_stop(chunk.reached_eos, final_max=len(self.tail_tokens) >= self.final_max_tokens,
                                  context_full=full)
        wave = self._render(chunk.tokens, last=finished, flush=False)
        self._emit(unit, self._fade(wave) if finished else wave)
        if finished:
            self._reset_context()

    def _log_stop(self, eos: bool, *, legacy: bool = False, final_max: bool = False, context_full: bool = False) -> bool:
        """Record why the closing chunk stopped and return whether the reply is finished."""
        ceiling = self._speech_ceiling()
        if eos:
            reason = "eos"
        elif context_full:
            reason = "context_max"
        elif legacy:
            reason = "legacy_limit"
        elif self.reply_tokens >= ceiling:
            reason = "ceiling"
        elif final_max:
            reason = "final_max"
        else:
            reason = "continue"
        self.chunk_log[-1].update(reply_tokens=self.reply_tokens, ceiling=ceiling, stop_reason=reason)
        return reason != "continue"

    def _fade(self, wave):
        """Fade the end of a reply's speech out (raised cosine, fade_end_ms)."""
        if wave is None or not wave.size or self.fade_end_ms <= 0:
            return wave
        n = min(wave.shape[-1], int(RATE_OUT * self.fade_end_ms / 1000))
        ramp = 0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, n, dtype=np.float32)))
        out = wave.copy()
        out[..., -n:] = out[..., -n:] * ramp.astype(out.dtype)
        return out

    def _speech_ceiling(self) -> int:
        """Most speech tokens a reply may take: generous for its words (25
        tokens are one second; digits and symbols are said as whole words),
        but a stop to the rare case where the model never signals the end and
        would otherwise babble on."""
        text = self.reply_text
        spoken_length = len(text) + 3 * sum(c.isdigit() for c in text) + 6 * sum(c in "£$€%" for c in text)
        return int(2.3 * spoken_length) + 15

    def _finish_tail(self, unit: Unit) -> None:
        while self.tail_open:
            yield from self._continue_tail(unit, budget=self.final_max_tokens)

    @staticmethod
    def _emit(unit: Unit, wave: np.ndarray | None) -> None:
        if wave is not None and wave.size:
            if not np.isfinite(wave).all():
                raise RuntimeError("speech synthesis produced nonfinite samples")
            unit.audio = wave if unit.audio is None else np.concatenate([unit.audio, wave])

    def expect_reply(self) -> None:
        """The listener is owed an answer (e.g. quiet mode was just lifted by a
        question): let the turn-taking nudge apply to the next silent seconds."""
        self.awaiting, self.heard_ms, self.since_user = True, 10_000.0, max(0, self.assist_after - 1)

    def cut_speech(self) -> None:
        """The listener talked over the end of a reply whose words were already
        complete: stop producing the rest of its speech."""
        with torch.inference_mode():
            self._reset_speech()

    # ---- bookkeeping ----------------------------------------------------------
    def offer(self, task_id: str, query: str, content: str, status: str = "ok") -> ReadyResult:
        return ReadyResult(task_id, query, content, status)

    def close(self) -> None:
        """Free this conversation's GPU memory now (its caches and the sound stage's
        state), rather than whenever the object is garbage-collected: a server holding
        a finished session for a while (21 Dec: ~0.6 GB after each call) turned the next
        caller away on a 24 GB card."""
        self.thinker.cache = None
        self.listener.reset()
        self.speech_cache = None
        self.renderer = None
        self.vocoder = None
