"""Run the optional assists for one session."""
import asyncio
import base64
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field, replace
from inspect import isawaitable, signature
from time import monotonic
from uuid import uuid4

from ._contract import events as wire

from .audit import configure, evaluate
from .agent import Agent, Request, answer
from .decider import Decider
from .link import RealtimeLink, SageLink
from .playback import valid_playback, wire_playback
from .self_speech import SelfSpeechFilter, _word
from .shaping import shape, wants_reading
from .profile import DEFAULT_USER_NAME, Profile
from .supervisor import (CHECK, HANDOFF, STEERING, Decision, adds_to_reply, check_question, check_verdict, classify_reply, consult,
                         consult_context, personal_request)
from .transcribe import AudioChunk, ExternalTranscripts, Transcriber, Transcript, UtteranceCutter, plausible_transcript
from .wake import addressed, dismissed, follow_up, unfinished


HISTORY = 256
WAIT_SECONDS = 30
PENDING = "pending:"  # in place of a call id: a hand-over that has not reached the agent yet
RESTART = "Disregard what you began to say. Say this answer from its first word, in exactly these words"
READ_ON = "Read the next part aloud in exactly these words"
JOIN_WAIT = 8  # Seconds a held hand-over waits for the transcript of the utterance that continues it.


def remember(mapping, key, value):
    mapping.pop(key, None)
    mapping[key] = value
    if len(mapping) > HISTORY:
        oldest = next(iter(mapping))
        return mapping.pop(oldest)


@dataclass
class Turn:
    uid: str
    start: int
    voice_ms: float | None = None
    text: str = ""
    steered: bool = False    # its words changed or withdrew a running request: they are no request of their own
    held: str | None = None  # model offer for wake detection
    offers: dict[str, str | None] = field(default_factory=dict)  # held id -> result call or None
    asked: bool = False
    decision: Decision | None = None
    replies: dict[str, dict] = field(default_factory=dict)
    checked: set[str] = field(default_factory=set)
    granted: bool = False
    granted_at: float | None = None
    handover_ttl: float = 12.0
    call_deadline: float | None = None
    waiting_handover: str | None = None
    handled: set[str] = field(default_factory=set)
    handed_over: bool = False
    personal: bool = False          # call: handed over on the transcript, without waiting for the supervisor
    echo: bool = False              # its only transcript was the agent's own speech
    pending_call: str | None = None
    handover_id: str | None = None
    early: asyncio.Task | None = None
    partial: str = ""
    short: bool = False
    end: int | None = None
    listening: asyncio.Task | None = None
    retried: int = 0                # hand-overs sent again after expiring
    plain_scheduled: bool = False   # a plain grant is pending in case no held reply arrives
    grant_sent: bool = False        # any grant went out for this utterance
    after: str | None = None
    revision: int = 0
    audit_context: dict | None = None
    audited_reply: str | None = None
    speaking: bool = False
    active: str | None = None       # the reply being spoken to this utterance
    ended: asyncio.Event | None = None  # set when that reply is over
    answered: bool = False          # the agent's answer for it has been returned
    silenced: set[str] = field(default_factory=set)
    dispatched: bool = False
    injected: bool = False
    waiting_say: tuple[Decision, str | None] | None = None
    shadow_start: float = 0
    separate_outcome: str = "leave"
    separate_ms: float | None = None
    shadow_tasks: set = field(default_factory=set)
    shadow_logged: set[str | None] = field(default_factory=set)
    hold: "Consultation | None" = None  # a hand-over kept back at a mid-sentence pause
    hold_timer: asyncio.TimerHandle | None = None
    held_once: bool = False         # this request was held or joined once: it is never held again
    joining: "Turn | None" = None   # the held turn this utterance may continue
    prefix: str = ""                # that turn's words, once joined
    joined: bool = False            # this turn's words went to the utterance that continued it


def reviewable(reply):
    return (reply.get("source", {}).get("kind") == "model"
            and (reply.get("reason") == "completed"
                 or (reply.get("reason") in ("interrupted", "cancelled") and bool(reply["text"].strip()))))


@dataclass(frozen=True)
class Consultation:
    decision: Decision
    reason: str
    text: str
    promised: dict | None
    cut: bool | None
    running: str | None = None  # the call that steer and cancel were offered for
    original: str = ""          # and what it was asked


@dataclass(frozen=True)
class AuditResult:
    decision: Decision
    context: dict
    revision: int
    rid: str | None
    elapsed: float
    error: str | None


@dataclass(frozen=True)
class CheckResult:
    reply: dict
    query: str
    confirmed: bool
    correction: str
    fields: dict


@dataclass(frozen=True)
class Grant:
    key: str
    reason: str | None = None  # Result offers need no wake decision.


@dataclass(frozen=True)
class AgentCall:
    cid: str
    uid: str | None
    query: str
    event: dict


class _SessionSnapshot(dict):
    """Envelope for an unmodified wire value, including malformed inputs."""


class HostedSettings(dict):
    """Local metadata, distinct from untrusted wire and patch keys."""


class Assist:
    """Consume one link. Slow calls run alongside the event reader."""

    @classmethod
    async def connect(cls, url, transcriber=None, decider=None, *, names=None, profile=None, settings=None,
                      token=None, on_receive=None, **options):
        settings = dict(settings or {})
        if profile:
            settings["profile"] = asdict(profile)
        if options.get("attention_s") is not None:
            settings["attention_s"] = options["attention_s"]
        if names or (names is None and profile):
            settings["speak"] = "never"
        if token is not None:
            settings["token"] = token
        if on_receive is not None:
            settings["on_receive"] = on_receive
        link = await RealtimeLink.connect(url, **settings)
        try:
            assist = cls(link, transcriber, decider, names=names, profile=profile, **options)
            if assist._follow_attention_settings and "attention_s" in settings:
                await assist.observe_settings(dict(attention_s=settings["attention_s"]))
            return assist
        except BaseException:
            await link.aclose()
            raise

    def __init__(self, link: SageLink, transcriber: Transcriber | ExternalTranscripts | None = None,
                 decider: Decider | None = None, *, agent: Agent | None = None, on_steer=None, on_cancel=None,
                 names: Sequence[str] | None = None,
                 profile: Profile | None = None, attention_s: float | None = None, on_decision=None, result_filter=None, request_wrapper=None,
                 supervisor: bool = True, checks: bool | None = None, promises: bool = True, early_handoff: bool = False,
                 personal_handover: bool = True, judged_address: bool = False,
                 audit: str = "separate", auditor: dict | Decider | None = None,
                 voice_filter: bool = True, self_speech_filter: bool | None = None, camera: bool = False, promise_delay: float = 2,
                 supervisor_options: dict | None = None, check_options: dict | None = None,
                 continuation_s: float = 2.0, spoken_words: int = 90, long_spoken_words: int = 110,
                 long_parts: int = 6, truncated_note: str = "",
                 personal_interrupts: bool = True,
                 rate: int = 24000, float32: bool = False, on_event=None, on_utterance=None,
                 clock: Callable[[], float] = monotonic, uuid_factory=uuid4, log: Callable[[dict], None] = lambda event: None):
        self.clock = clock
        self.uuid_factory = uuid_factory
        self.link, self.transcriber, self.decider = link, transcriber, decider
        if audit not in ("separate", "merged", "shadow"):
            raise ValueError("Invalid audit mode")
        self.audit = audit
        self.auditor, self.audit_options = (configure(decider, auditor)
                                            if supervisor and audit != "separate" else (None, {}))
        if audit != "separate" and self.auditor is None:
            log(dict(type="assist.warning", reason="no_auditor", audit=audit, fallback="separate"))
            self.audit = "separate"
        self.personal_handover = personal_handover
        self.judged_address = judged_address
        self.plain_grant_delay = 1.0
        self.self_speech = SelfSpeechFilter(rate)
        self.self_speech_filter = self_speech_filter
        settings = getattr(link, "settings", {}) or {}
        self.raw = settings.get("input", {}).get("echo") == "raw"
        self.profile = profile
        self._profiles: dict[str, Profile] = {}
        self.on_decision, self.result_filter, self.request_wrapper = on_decision, result_filter, request_wrapper
        self._follow_attention_settings = attention_s is None
        self._attention_turn = self._attention_command = None
        if attention_s is None:
            attention_s = profile.attention_s if profile else 20.0
        self._set_attention(attention_s)
        self._profile_names = names is None
        if names is None:
            names = profile.names if profile else ()
        self.agent, self.names, self.log = agent, tuple(names), log
        self.on_steer, self.on_cancel = on_steer, on_cancel
        self.running: dict[str, tuple[Request, str]] = {}  # call id -> the request the agent is answering, and its plain query
        self.abandoned: set[str] = set()                   # cancelled calls whose agent has not returned yet
        self.wake_enabled = True  # Hosted sessions may use names solely as transcription hints.
        self.supervisor, self._checks, self.promises = supervisor, checks, promises
        self.early_handoff, self.voice_filter, self.camera = early_handoff and self.audit != "merged", voice_filter, camera
        self.promise_delay, self.continuation_s = promise_delay, continuation_s
        self._closed = False
        self.spoken_words, self.long_spoken_words, self.truncated_note = spoken_words, long_spoken_words, truncated_note
        self.personal_interrupts = personal_interrupts
        self.cut = deque(maxlen=4)  # (second, utterance, words) of replies this session stopped
        self.long_parts, self.reading = long_parts, {}  # reading: the id a spoken part answers to -> what follows it
        self.supervisor_options, self.check_options = supervisor_options, check_options
        if self.names and isinstance(link, RealtimeLink) and link.settings.get("speak") != "never":
            raise ValueError('Use Assist.connect(..., names=...) or connect with speak="never"')
        self.on_event, self.on_utterance = on_event, on_utterance
        self.cutter = None if isinstance(transcriber, ExternalTranscripts) else UtteranceCutter(rate, float32=float32)
        self.frames = deque(maxlen=60)
        self.lines: deque[tuple[str | tuple | None, str]] = deque(maxlen=14)
        self.turns: dict[str, Turn] = {}
        self.current: str | None = None
        self.speak = settings.get("speak", "always")
        self.quiet = self.muted = False
        self.second = self.seq = 0
        self.tasks: set[asyncio.Future] = set()
        self.waiting: dict[str, tuple[Transcript, asyncio.TimerHandle]] = {}
        self.pending: dict[str, Turn] = {}
        self.replies: dict[str, dict] = {}
        self.covered: dict[str, Turn] = {}
        self.calls = {}
        self.grants = {}

    @property
    def checks(self):
        return self.speak != "always" if self._checks is None else self._checks

    @property
    def _unchecked_call(self):
        return self.speak == "always" and not self.checks

    def observe_grant_delay(self, seconds):
        """Configure the plain grant timer before starting the event reader."""
        self.plain_grant_delay = seconds

    @property
    def attention_s(self):
        return self._attention_s

    @attention_s.setter
    def attention_s(self, seconds):
        self._set_attention(seconds)
        self._follow_attention_settings = False

    def _set_attention(self, seconds):
        if type(seconds) not in (int, float) or not 0 <= seconds < float("inf"):
            raise ValueError("attention_s must be finite and nonnegative")
        self._attention_s = seconds
        if not seconds:
            self._attention_turn = None

    def _attentive(self, turn):
        # Input sequences count seconds, independent of transcription and supervisor latency.
        return (self._attention_turn is not None and turn.uid != self._attention_turn
                and -self._attention_overlap <= turn.start - self._attention_end <= self.attention_s)

    @property
    def user_name(self) -> str:
        return self.profile.user_name if self.profile else DEFAULT_USER_NAME

    async def update_profile(self, profile: Profile) -> None:
        """Request a replacement. handle() applies it on server confirmation."""
        settings = dict(profile=asdict(profile))
        if self._profile_names and not self.names:
            settings["speak"] = "never"
        key = self.uuid_factory().hex
        self._profiles[key] = profile
        try:
            await self.link.send(dict(type="session.update", event_id=key, session=dict(sage=settings)))
        except BaseException:
            self._profiles.pop(key, None)
            raise

    def _profile_response(self, event):
        key = wire.error_id(event)
        if not key:
            # Do not treat a queued handshake or unrelated settings as confirmation.
            # Legacy duck-typed links can predate the capability.
            if getattr(self.link, "profile_receipts", SageLink.profile_receipts):
                return
            # Links without request ids deliver settings responses in send order.
            if event["type"] == "error":
                detail = event.get("error") or event
                if isinstance(detail, dict) and detail.get("code") not in (None, "unsupported_sage_setting"):
                    return
            key = next(iter(self._profiles))
        profile = self._profiles.pop(key, None)
        if profile is None:
            return
        if event["type"] == "session.updated" and event["session"]["sage"].get("profile_set"):
            self.observe_profile(profile)
        else:
            self.log(dict(type="assist.warning", error="Profile update rejected", event_id=key))

    def observe_profile(self, profile: Profile):
        """Apply a confirmed profile while respecting explicit local overrides."""
        self.profile = profile
        if self._follow_attention_settings:
            self._set_attention(profile.attention_s)
        if self._profile_names:
            self.names = profile.names

    async def reseed(self, items, *, profile: Profile | None = None) -> None:
        """Replay (role, text) pairs on a fresh link before sending any audio."""
        if profile is not None:
            await self.update_profile(profile)
        for role, text in items:
            if role not in ("user", "assistant"):
                raise ValueError("Expected user or assistant")
            part = dict(type="input_text" if role == "user" else "output_text", text=text)
            await self._send(wire.CONVERSATION_ITEM_CREATE, item=dict(type="message", role=role, content=[part]))
            self.observe_context([(role, text)])

    def observe_agent_answer(self, content: str):
        """Remember a function output supplied by the caller."""
        self.lines.append((None, f"[backend answered: {content}]"))

    def observe_context(self, items):
        """Remember context items already sent by a caller."""
        for role, text in items:
            self.lines.append((None, ("You: " if role == "user" else "Model: ") + text))

    async def mute(self, on: bool) -> None:
        """Use session.update so every participant sees the effective mute setting."""
        if on:
            self._attention_turn = None
            self.muted = True
        await self.link.send(dict(type="session.update", session=dict(sage=dict(mute=on))))

    async def playback(self, reply_id: str, played_ms: float, at_sample: int, queued_ms=None):
        """Report actual speaker progress on the append sample clock."""
        report = wire.playback_event(reply_id, played_ms, at_sample, queued_ms)
        await self.link.send(wire_playback(report.copy()))
        self.observe_playback(report)

    def observe_playback(self, report: dict) -> bool:
        """Record the original report and indicate whether it is valid and current."""
        return self.self_speech.note_playback(report) and valid_playback(report)

    def observe_transcript(self, transcript: Transcript) -> None:
        """Queue an external final or revision, including before the final unit."""
        if not isinstance(self.transcriber, ExternalTranscripts):
            raise TypeError("ExternalTranscripts required")
        self.transcriber.submit(transcript)

    async def send_control(self, event: dict) -> None:
        await self.link.send(event)

    async def answer_call(self, call_id: str, text: str) -> bool:
        """Return an answer and report whether it was delivered. In a call, an answer to our hand-over that
        the voice already gave is withdrawn instead (False). A repeated call returns the first outcome."""
        entry = self.calls.get(call_id)
        if isinstance(entry, Turn):
            entry = self.calls[call_id] = self._start(self._settle(entry, call_id, text))
        if isinstance(entry, asyncio.Future):
            return await asyncio.shield(entry)
        await self._output(call_id, dict(reply=self._shape(call_id, None, text)))
        return True

    async def _settle(self, turn, cid, text):
        if await self._repeats(turn, cid, text):
            return False
        form = turn.decision.form if turn.decision else "short"
        await self._return(turn, cid, turn.uid, text, form)
        return True

    async def _return(self, turn, cid, uid, text, form):
        """Hand the agent's answer to the voice to be spoken. After a reply of the voice's own was stopped, the
        model's last words are half a sentence, and it has been heard to finish that sentence instead of
        reading the answer ("…is at 3" / "p.m. on Thursday."). The answer then comes with an instruction to
        begin it from its first word."""
        if turn:
            turn.answered = True  # From here a reply to this utterance is the answer being read.
        if turn and turn.silenced:
            event_id = self.uuid_factory().hex
            spoken = self._shape(cid, uid, text, form, event_id)
            await self._send("sage.inject", event_id=event_id, call_id=cid, query=RESTART, content=spoken)
            if turn.pending_call == cid:
                turn.pending_call = None  # This call's answer is no result the server will admit under its id.
        else:
            spoken = self._shape(cid, uid, text, form)
            await self._output(cid, dict(reply=spoken))
        return spoken

    def _cut_echo(self, turn, text):
        """Whether an utterance is only words of a reply stopped in the seconds before it began."""
        heard = [w for w in (_word(t) for t in text.split()) if w]
        for second, owner, words in self.cut:
            if owner == turn.uid or not heard or not -2 <= turn.start - second <= 4:
                continue
            rest = iter(words)
            if all(word in rest for word in heard):  # in order, gaps allowed
                return True
        return False

    async def _silence(self, turn):
        """Stop the voice's own reply to a request about the owner's data. The voice starts answering about
        a second before the words are known, it can only invent, and the server hands nothing over while a
        reply is being spoken: the agent would be asked only after the invention was heard in full."""
        rid = turn.active
        if (not rid or rid in turn.silenced or turn.answered or not self.personal_interrupts
                or not self._unchecked_call or self.muted):
            return
        turn.silenced.add(rid)
        self._decision(turn, "silenced", "personal-request", turn.text, reply_id=rid)
        await self._send("sage.cancel", target=rid)

    def _shape(self, cid, uid, text, form="short", key=None, part=1):
        """What is said of an answer: a short answer in full, a long one up to a sentence end. The integrator
        keeps the full text; the log says what was left out. A text the user asked to hear at length is read
        on in further parts (see _read_on), so nothing is announced as left out until the last of them."""
        turn = self.turns.get(uid)
        if turn and wants_reading(turn.text):  # A hand-over the supervisor did not decide carries no form.
            form = "long"
        more = form == "long" and part < self.long_parts
        words = self.spoken_words and (self.long_spoken_words if form == "long" else self.spoken_words)
        spoken, remainder = shape(text, words, "" if more else self.truncated_note, closing=not more)
        if more and remainder:
            remember(self.reading, key or cid, (cid, uid, remainder, part))
        self.log(dict(type="assist.result", call_id=cid, utterance_id=uid, spoken=spoken, remainder=remainder,
                      truncated=bool(remainder), **(dict(part=part) if part > 1 else {})))
        return spoken

    async def _read_on(self, key, reply):
        """The part just spoken has more after it: say the next one, unless the listener stopped the reading."""
        cid, uid, rest, part = self.reading.pop(key)
        stopped = ("interrupted" if reply.get("reason") != "completed" else "muted" if self.muted else "quiet" if self.quiet
                   else "new_utterance" if self._spoke_since(uid) else None)
        if stopped:
            self.log(dict(type="assist.read_stopped", call_id=cid, utterance_id=uid, reason=stopped, remainder=rest))
            return
        event_id = self.uuid_factory().hex
        spoken = self._shape(cid, uid, rest, "long", event_id, part + 1)
        # Without utterance_id: the server would drop the part for any newer utterance, the agent's own echo included.
        await self._send("sage.inject", event_id=event_id, query=READ_ON, content=spoken)

    async def _stop_reading(self, uid):
        """The listener said something: a reading for an earlier request ends with the part being spoken."""
        for key, (cid, asked, rest, _) in list(self.reading.items()):
            if asked != uid:
                del self.reading[key]
                self.log(dict(type="assist.read_stopped", call_id=cid, utterance_id=asked, reason="new_utterance", remainder=rest))
                if key != cid:  # A part still waiting to be spoken is withdrawn.
                    await self._send("sage.cancel", target=key)

    def _spoke_since(self, uid):
        """Whether the listener has said anything since the request. An utterance without words (noise, or
        the reading's own echo) does not stop a reading; speech over it interrupts the reply itself."""
        later = list(self.turns)
        later = later[later.index(uid) + 1:] if uid in self.turns else []
        return any(self.turns[key].text and not self.turns[key].steered for key in later)

    async def aclose(self) -> None:
        self._closed = True  # A decision still in flight must not arm a new hold.
        self._clear_holds()
        await self.link.aclose()

    async def append(self, pcm: bytes) -> None:
        """Send mono little-endian samples in the configured PCM16 or float32 format."""
        size = len(pcm) if isinstance(pcm, (list, tuple)) else memoryview(pcm).nbytes
        if size % 2:
            raise ValueError("PCM16 needs whole samples")
        self.observe_audio(pcm)
        await self.link.send(wire.append_event(pcm))

    def observe_audio(self, pcm: bytes):
        """Tee an append already sent by another client, in its original format."""
        if self.cutter:
            self.cutter.append(pcm)

    async def frame(self, jpeg: bytes) -> None:
        """Send a camera frame. Enable camera to share it with the agent."""
        part = dict(type="input_image", image_url="data:image/jpeg;base64," + base64.b64encode(jpeg).decode())
        await self.link.send(dict(type=wire.CONVERSATION_ITEM_CREATE, item=dict(type="message", role="user", content=[part])))
        self.observe_frame(jpeg)

    def observe_frame(self, jpeg: bytes):
        if self.camera:
            if self.frames and self.frames[-1][0] == self.second:
                self.frames.pop()
            self.frames.append((self.second, jpeg))

    def _frames(self, turn):
        recent = [(self.second - n, jpeg) for n, jpeg in self.frames if self.second - n <= 60]
        window = [f for f in recent if not turn or self.second - f[0] >= turn.start - 2] or recent[-1:]
        if len(window) > 3:
            window = [window[0], window[round((len(window) - 1) / 2)], window[-1]]
        return tuple(window)

    def _start(self, coro):
        task = asyncio.ensure_future(coro)
        self.tasks.add(task)

        def done(t):
            self.tasks.discard(t)
            if not t.cancelled() and (error := t.exception()):
                self.log(dict(type="assist.error", error=str(error)))

        task.add_done_callback(done)
        return task

    async def run(self) -> None:
        """Read until the link ends. The caller owns and closes the link."""
        if isinstance(self.transcriber, ExternalTranscripts):
            self._start(self._updates(self.transcriber))
        try:
            async for event in self.link.events():
                await self.handle(event)
        finally:
            for _, timer in self.waiting.values():
                timer.cancel()
            self.waiting.clear()
            pending = self.tasks.copy()
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
            self._clear_holds()
            for turn in self.turns.values():
                self._drop_say(turn, "session_ended")

    async def _send(self, kind, **fields):
        event = dict(type=kind, **{"event_id": self.uuid_factory().hex, **fields})
        if kind == "response.create" and fields.get("sage", {}).get("held_id"):
            self._attention_command = event["event_id"]
        if kind == "sage.handover":
            turn = self.turns[fields["utterance_id"]]
            turn.handover_ttl = fields.get("ttl_ms", 12000) / 1000
            remember(self.pending, event["event_id"], turn)
        self.log(dict(type="assist.command", event=event))
        try:
            await self.link.send(event)
        except BaseException:
            if event["event_id"] == self._attention_command:
                self._attention_turn = None
            self.pending.pop(event["event_id"], None)
            raise

    async def handle(self, event: dict) -> None:
        """Process one ordered server event."""
        try:
            seq = event.get("seq")
            if seq is not None:
                if not isinstance(seq, int):
                    raise ValueError("Invalid sequence")
                if seq <= self.seq:
                    return
                self.seq = seq
            kind = event.get("type")
            if not kind:
                raise ValueError("Missing event type")
            await self._handle(event, kind)
            for hook in (self.on_event, self.on_utterance if kind == "sage.utterance" else None):
                if hook:
                    result = hook(event)
                    if isawaitable(result):
                        await result
        except Exception as error:
            self.log(dict(type="assist.error", error=str(error)))

    async def observe_settings(self, settings: dict, *, profile=None, names=None, wake_enabled=None):
        """Apply a patch, an ordered wire snapshot, or hosted-only metadata."""
        if profile is not None:
            self.observe_profile(profile)
        if names is not None:
            self.names = tuple(names)
        if wake_enabled is not None:
            self.wake_enabled = wake_enabled
        if isinstance(settings, HostedSettings):
            # The driver needs profile metadata before changing permissions.
            # LocalLink delivers effective attention later, with mute and speak.
            if "profile" in settings:
                self.profile = settings["profile"]
            return
        if isinstance(settings, _SessionSnapshot):
            settings = settings["sage"]
            if "input" in settings:
                self.raw = settings["input"].get("echo") == "raw"
            self.muted = settings.get("mute", False)
            self.quiet = settings.get("quiet", False)
        else:
            if "echo" in settings.get("input", {}):
                self.raw = settings["input"].get("echo") == "raw"
            self.muted = settings.get("mute", self.muted)
            self.quiet = settings.get("quiet", self.quiet)
        previous = self.speak
        self.speak = settings.get("speak", self.speak)
        if self.muted or (previous != self.speak and self.speak != "always"):
            self._attention_turn = None
            for pending in self.turns.values():
                pending.revision += 1
                self._drop_say(pending, "session_changed")
                pending.pending_call = None
                pending.granted = False
                pending.granted_at = None
        if self.muted or self.quiet:
            self._attention_turn = None
        if self._follow_attention_settings and "attention_s" in settings:
            self._set_attention(settings["attention_s"])
        if self.speak == "always":
            self._attention_turn = None
            if previous != "always":
                for pending in self.turns.values():
                    if pending.uid != self.current or self.muted:
                        pending.waiting_handover = None
                if current := self.turns.get(self.current):
                    await self._release_handover(current)

    async def _handle(self, event, kind):
        if kind in ("sage.reply.done", "sage.reply_held", "error"):
            self.log(event)
        uid = event.get("utterance_id")
        turn = self.turns.get(uid)
        if kind == "sage.utterance" and (
            not uid or not isinstance(event.get("started_seq"), int) or not isinstance(event.get("ended_seq", 0), int)
        ):
            raise ValueError("Invalid utterance")
        if kind == "sage.unit" and not isinstance(event.get("input_seq"), int):
            raise ValueError("Invalid unit")
        self.self_speech.observe(event)
        cut = self.cutter.feed(event) if self.cutter else None
        if self._profiles and kind in ("session.updated", "error"):
            self._profile_response(event)
        if kind == "session.updated":
            settings = event.get("session", {}).get("sage", {})
            await self.observe_settings(_SessionSnapshot(sage=settings))
        elif kind == "sage.utterance":
            if not turn:
                prior = self.turns.get(self.current)
                self.current = uid
                turn = Turn(uid, event.get("started_seq"))
                if prior and prior.hold:  # A held request waits for these words, within bounds.
                    turn.joining = prior
                    prior.hold_timer.cancel()
                    prior.hold_timer = asyncio.get_running_loop().call_later(JOIN_WAIT, self._release_hold, prior)
                if evicted := remember(self.turns, uid, turn):
                    self._drop_say(evicted, "evicted")
            if "ended_seq" in event:
                turn.end = event.get("ended_seq")
                if uid == self._attention_turn:
                    self._attention_end = max(self._attention_end, turn.end)
                turn.short = turn.end - turn.start <= 1 and event.get("source") != "text"
        elif kind == "sage.unit":
            self.second = event.get("input_seq")
            for admitted in event.get("admitted", ()):
                if admitted.get("kind") == "result":
                    for pending in self.turns.values():
                        if pending.pending_call == admitted.get("id"):
                            pending.pending_call = None
                            pending.answered = True
            self.quiet = event.get("quiet", self.quiet)
            if self.quiet:
                self._attention_turn = None
            if turn and event.get("action") == "speak" and event.get("reply_id"):
                if turn.active != event["reply_id"]:
                    turn.active, turn.ended = event["reply_id"], asyncio.Event()
                if turn.personal:
                    await self._silence(turn)
            elif turn and turn.active and event.get("action") != "speak":
                turn.active = None  # The voice is listening again: whatever it was saying is over.
                turn.ended.set()
            if cut and (target := self.turns.get(cut.utterance_id)):
                target.voice_ms = cut.voice_ms
                if self.transcriber:
                    target.listening = self._start(self._listen(target, cut.audio, target.listening))
            if isinstance(self.transcriber, ExternalTranscripts):
                if turn and event.get("user_speaking") and event.get("voice_ms") is not None:
                    turn.voice_ms = (turn.voice_ms or 0) + event.get("voice_ms")
                for key in list(self.waiting):
                    target = self.turns.get(key)
                    if target is None or (target.end is not None and target.end <= self.second):
                        transcript, timer = self.waiting.pop(key)
                        timer.cancel()
                        if target:
                            await self.transcript(transcript)
            if turn and (self.early_handoff or self.audit != "separate") and event.get("action") == "speak":
                turn.speaking = True
                turn.partial += event.get("text", "")
                self._early(turn)
        elif kind == "sage.reply_held" and turn:
            held = event.get("held_id")
            if not held:
                return
            if event.get("kind") == "result":
                call = event.get("call_id")
                if not call:
                    return
                turn.offers[held] = call
                # A fallback must not renew a grant that the server let expire.
                now = self.clock()
                if (turn.granted and turn.pending_call == call
                        and (turn.call_deadline is None or now < turn.call_deadline)
                        and (turn.granted_at is None or now < turn.granted_at + turn.handover_ttl + 120)):
                    await self._execute(turn, Grant(held))
            else:
                turn.offers[held] = None
                turn.held = held
                await self._wake(turn)
        elif kind == "sage.reply_dropped":
            held = event.get("held_id")
            held_turn = next((t for t in self.turns.values() if held in t.offers), None)
            if held_turn is not None:
                call = held_turn.offers.pop(held)
                if held_turn.held == held:
                    held_turn.held = None
                if call and call == held_turn.pending_call:
                    held_turn.pending_call = None
                # Granted (by us or by the client): a hand-over held back for this turn may go now.
                if event.get("reason") == "granted":
                    held_turn.granted = True
                    held_turn.granted_at = self.clock()
                if held_turn.granted:
                    await self._release_handover(held_turn)
        elif kind == "sage.frames.cleared":
            self.frames.clear()
        elif kind == "sage.reply.done":
            rid = event.get("reply_id")
            if not rid or not isinstance(event.get("text"), str):
                raise ValueError("Invalid reply")
            remember(self.replies, rid, event)
            self.lines.append((("reply", uid), "Model: " + event["text"]))
            if turn:
                if turn.pending_call and event.get("source", {}).get("call_id") == turn.pending_call:
                    turn.pending_call = None
                if uid == self._attention_turn:
                    self._attention_end = event.get("last_seq", self.second)
                    self._attention_overlap = 2 if event.get("reason") == "interrupted" else 0
                turn.partial = ""
                turn.speaking = False
                if turn.active == rid:
                    turn.active = None
                    turn.ended.set()
                if rid in turn.silenced and event["text"].strip():
                    self.cut.append((self.second or 0, uid, [_word(w) for w in event["text"].split()]))
                if reviewable(event):
                    self._drop_say(turn, "model_reply")
                    remember(turn.replies, rid, event)
                    if self.speak != "always" and not turn.granted:
                        turn.granted_at = self.clock()
                        turn.granted = True
                    self._review(turn, event)
                    if turn.waiting_handover is not None:
                        turn.waiting_handover = None
                        turn.asked = True
                        await self._covered_reply(turn, event)
                    if (turn.audit_context and turn.audited_reply != rid
                            and (self.audit == "shadow" or not turn.asked)):
                        self._audit(turn, event)
                elif self.audit == "merged" and event.get("source", {}).get("kind") != "model":
                    self._drop_say(turn, "superseded")
                    # An inject or agent result supersedes any unfinished voice audit.
                    turn.revision += 1
                    turn.audit_context = None
            source = event.get("source") or {}
            for key in (source.get("call_id"), source.get("command_id")):
                if key in self.reading:
                    await self._read_on(key, event)
            await self._resolve(rid)
        elif kind in ("sage.command", "error"):
            if kind == "sage.command":
                self.log(event)
                key = event.get("id")
            else:
                key = wire.error_id(event)
            status = event.get("status")
            status = event.get("status")
            if key in self.reading and (kind == "error" or status in ("cancelled", "rejected", "expired")):
                cid, uid, rest, _ = self.reading.pop(key)  # The part before this one was never spoken either.
                self.log(dict(type="assist.read_stopped", call_id=cid, utterance_id=uid,
                              reason=event.get("reason") or status or "error", remainder=rest))
            if key and key == self._attention_command and (kind == "error" or status == "rejected"):
                self._attention_turn = None
            if status in ("cancelled", "rejected", "expired"):
                for pending in self.turns.values():
                    if pending.pending_call and (pending.pending_call in (key, event.get("call_id"))
                                                 or key == pending.handover_id):
                        pending.pending_call = None
            if status == "queued" or not (owner := self.pending.pop(key, None)):
                return
            if status == "applied":
                owner.call_deadline = self.clock() + 120
                owner.handover_id = key
                owner.pending_call = event.get("call_id")
            elif status == "covered" and event.get("reason") == "model_replied":
                rid = event.get("reply_id")
                remember(self.covered, rid, owner)
                await self._resolve(rid)
            elif status not in ("applied", "covered"):
                owner.asked = False
                self.log(dict(type="assist.handover_failed", utterance_id=owner.uid,
                              status=status, reason=event.get("reason")))
                # A call sends an expired hand-over again, twice at most, also for an earlier utterance:
                # the verdict may have arrived during a long reply. Elsewhere only the current one, once.
                call = self._unchecked_call
                if (status == "expired" and owner.retried < (2 if call else 1) and not self.muted
                        and (call or owner.uid == self.current)):
                    owner.retried += 1
                    self._decision(owner, "retry", "expired", owner.decision.query)
                    await self._handover(owner, owner.after)
        elif kind == wire.RESPONSE_FUNCTION_CALL_ARGUMENTS_DONE and event.get("name") == "ask_agent":
            cid = event.get("call_id")
            if not cid:
                raise ValueError("Missing call_id")
            if cid in self.calls:
                return
            remember(self.calls, cid, None)
            try:
                uid = (event.get("sage") or {}).get("utterance_id")
                turn = self.turns.get(uid)
                query = wire.call_request(event, required=False)
                if not isinstance(query, str) or not query.strip():
                    raise ValueError("Missing request")
            except Exception as error:
                self.log(dict(type="assist.error", call_id=cid, error=str(error)))
                await self._output(cid, dict(error="Invalid ask_agent request"))
                return
            await self._execute(turn, AgentCall(cid, uid, query, event))

    async def _listen(self, turn: Turn, audio: AudioChunk, previous):
        if previous:
            await asyncio.gather(previous, return_exceptions=True)
        transcript = await self.transcriber.transcribe(audio, utterance_id=turn.uid, hints=self.names)
        text = (turn.text[len(turn.prefix):] + " " + transcript.text).strip()
        await self.transcript(Transcript(turn.uid, text, transcript.confidence))

    async def _updates(self, source: ExternalTranscripts):
        async for transcript in source.updates():
            try:
                uid = transcript.utterance_id
                turn = self.turns.get(uid)
                if turn and (turn.end is None or turn.end > self.second):
                    if prior := self.waiting.pop(uid, None):
                        prior[1].cancel()
                    timer = asyncio.get_running_loop().call_later(WAIT_SECONDS, self.waiting.pop, uid, None)
                    if evicted := remember(self.waiting, uid, (transcript, timer)):
                        evicted[1].cancel()
                else:
                    await self.transcript(transcript)
            except Exception as error:
                self.log(dict(type="assist.error", error=str(error)))

    async def transcript(self, transcript: Transcript) -> None:
        """Supply a completed utterance or revision after its last unit."""
        uid, text = transcript.utterance_id, transcript.text.strip()
        turn = self.turns.get(uid)
        if turn is None:
            self.log(dict(type="assist.error", utterance_id=uid, error="Unknown utterance"))
            return
        # Raw microphones carry the agent's voice. So can a cancelled one, briefly: playback reports
        # make it possible to tell, so the filter follows them when the integrator has not chosen.
        enabled = (self.raw or bool(self.self_speech.reports)) if self.self_speech_filter is None else self.self_speech_filter
        if text and enabled:
            removed = []
            text = self.self_speech.clean(text, turn.start, turn.end or max(turn.start, self.second),
                                          removed=removed, utterance_id=uid)
            for phrase in removed:
                self.log(dict(type="assist.stripped", utterance_id=uid, text=phrase, reason="self_speech"))
            if not text:
                turn.text = ""
                self.log(dict(type="assist.dropped", utterance_id=uid, text=transcript.text, reason="self_speech"))
                turn.echo = True  # The agent's own echo asked nothing: no promise made to it is honoured.
                return
        if text and self._cut_echo(turn, text):
            # The first words of a reply we stopped come back through a loudspeaker a moment later ("What time
            # should I come in" was heard as the listener asking "What time?", and answered a second time). The
            # general filter does not judge lines this short.
            turn.text = ""
            self.log(dict(type="assist.dropped", utterance_id=uid, text=transcript.text, reason="self_speech"))
            turn.echo = True
            return
        if turn.joined or turn.prefix + text == turn.text:
            return
        turn.steered = False  # New words are judged anew.
        if text:
            await self._stop_reading(uid)
        turn.echo = False
        if not text or (self.voice_filter and turn.voice_ms is not None and not plausible_transcript(text, turn.voice_ms)):
            turn.text = ""
            self.log(dict(type="assist.dropped", utterance_id=uid, text=text, voice_ms=turn.voice_ms))
            return
        text = self._join(turn, text)
        if not turn.asked:
            turn.decision = turn.waiting_handover = None
        turn.revision += 1
        self._drop_say(turn, "revision")
        turn.audit_context = turn.audited_reply = None
        turn.shadow_logged.clear()
        turn.shadow_start = self.clock()
        turn.separate_ms = None
        turn.separate_outcome = "tool" if turn.asked else "leave"
        turn.text = text
        if self._attention_turn and dismissed(text):
            # Transcript delivery can lag speech. Compare utterance order even for tied starts.
            for key in reversed(self.turns):
                if key == uid:
                    self._attention_turn = None
                    break
                if key == self._attention_turn:
                    break
        self.log(dict(type="assist.transcript", utterance_id=uid, text=text[len(turn.prefix):], voice_ms=turn.voice_ms,
                      started_seq=turn.start, ended_seq=turn.end))
        if self.muted:
            return
        await self._wake(turn)
        self._early(turn)
        for reply in turn.replies.values():
            self._review(turn, reply, transcript=True)
        if not any(c.isalpha() for c in text) or (turn.short and len(text.split()) <= 1 and not self._attentive(turn)):
            return
        # Keep revisions in the same conversation slot.
        context = [line for key, line in self.lines if key != uid]
        for i, (key, _) in enumerate(self.lines):
            if key == uid:
                self.lines[i] = (uid, "You: " + text)
                break
        else:
            self.lines.append((uid, "You: " + text))
        if (self._unchecked_call and self.personal_handover and not self.quiet
                and not turn.handed_over and not turn.dispatched
                and personal_request(text, self.profile.abilities if self.profile else "")):
            # The owner's own data: the voice model can only invent it, and a finished invention would
            # cover a later hand-over. Ask the agent now, unconditionally, and skip the supervisor.
            # Half a question is no better here than anywhere: one that stops mid-sentence is held like any other.
            turn.personal, turn.asked = True, False
            turn.decision = decision = Decision("delegate", text)
            self._decision(turn, "delegate", "personal-request", text)
            await self._silence(turn)
            await self._act(turn, Consultation(decision, "personal-request", text, None, None), decision)
        elif not turn.handed_over:
            turn.personal = False  # A held request revised into something else is the supervisor's again.
        if self.auditor:
            # Freeze history once. A reply can arrive before its transcript.
            history = [line for key, line in self.lines if key not in (uid, ("reply", uid))]
            turn.audit_context = dict(latest=text, conversation=history)
            if self.audit == "shadow" or not (turn.asked or turn.injected):
                self._audit(turn, next(reversed(turn.replies.values()), None))
        if (self.audit != "merged" and self.supervisor and self.decider and not turn.asked
                and not (turn.personal and turn.hold)):
            self._separate(turn, self._consult(turn, text, context))

    async def _wake(self, turn, plain=False):
        # Grants are per held reply (an utterance can have several: the voice's reply, then the agent result's);
        # a plain grant, used only when nothing is held, is at most one per utterance.
        key = turn.held or f"plain:{turn.uid}"
        if plain and turn.held:
            return                              # a held reply arrived meanwhile; its own event granted it
        if not turn.held and turn.grant_sent:
            return                              # a plain grant is only for an utterance that has had no grant yet
        if (self.wake_enabled and self.names and turn.uid == self.current and key not in self.grants
                and turn.text and not self.muted and not self.quiet and not dismissed(turn.text)):
            named = addressed(turn.text, self.names)
            judged = bool(self.audit == "merged" or (self.supervisor and self.decider))
            wants = bool(turn.decision and turn.decision.decision in ("delegate", "answer"))
            reason = "addressed"
            if not named:
                if self._attentive(turn):
                    # With a supervisor its judgment decides (statements to the assistant count); without one, only
                    # questions and requests count as follow-ups.
                    if (judged and not wants) or (not judged and not follow_up(turn.text)):
                        return
                    reason = "attention"
                elif self.judged_address and judged and wants:
                    reason = "judged"          # no name, no window: the supervisor judged it was said to the assistant
                else:
                    return
            if not turn.held and not plain:
                # The voice may still offer a held reply; grant that by id if it comes, else a plain grant.
                if not turn.plain_scheduled:
                    turn.plain_scheduled = True
                    async def later():
                        await asyncio.sleep(self.plain_grant_delay)
                        await self._wake(turn, plain=True)
                    self._start(later())
                return
            await self._execute(turn, Grant(key, reason))

    def _log_say_drop(self, turn, rid, reason):
        self.log(dict(type="assist.dropped", utterance_id=turn.uid, reply_id=rid,
                      decision="say", reason=reason))

    def _drop_say(self, turn, reason):
        if turn.waiting_say:
            _, rid = turn.waiting_say
            turn.waiting_say = None
            self._log_say_drop(turn, rid, reason)

    def _hold(self, turn, result):
        """Keep back a call's hand-over whose transcript stops mid-sentence, once. True when it is held."""
        # A retry after a reply the user cut by talking on is still mid-sentence: it can be held and joined.
        retry = getattr(result, "promised", None) and not getattr(result, "cut", False)
        if (self._closed or self.audit != "separate" or self.speak != "always" or not self.continuation_s or retry
                or turn.held_once or not unfinished(turn.text)):
            self._unhold(turn)  # A retry after a finished reply, like a revision to a whole sentence, goes out now.
            return False
        if not turn.hold:
            if late := turn.uid != self.current:  # The next utterance began before this decision: it can still join.
                if list(self.turns)[-2:] != [turn.uid, self.current] or self.turns[self.current].text:
                    return False
                self.turns[self.current].joining = turn
            self._decision(turn, "hold", "trailing_word", result.decision.query)
            turn.hold_timer = asyncio.get_running_loop().call_later(JOIN_WAIT if late else self.continuation_s, self._release_hold, turn)
        turn.hold = result
        return True

    def _unhold(self, turn):
        if turn.hold_timer:
            turn.hold_timer.cancel()
        held, turn.hold, turn.hold_timer = turn.hold, None, None
        turn.held_once |= bool(held)
        return held

    def _clear_holds(self):
        for turn in self.turns.values():
            self._unhold(turn)

    def _release_hold(self, turn):
        # Nobody continued the sentence: it was a complete request after all, unless it is no longer wanted.
        held = self._unhold(turn)
        if self.quiet or not self._consult_current(turn, held):
            reason = "muted" if self.muted else "quiet" if self.quiet else "superseded"
            self.log(dict(type="assist.dropped", utterance_id=turn.uid, decision="hold", reason=reason))
        else:
            self._start(self._act(turn, held, held.decision))

    def _join(self, turn, text):
        """Adopt the words of a request held at a pause that this utterance continues. Returns the whole request."""
        held, turn.joining = turn.joining, None
        result = held and not held.asked and self._unhold(held)
        if result and (self.quiet or self.muted or not held.text or result.text != held.text):
            # The held words were withdrawn meanwhile, as at a release: nothing to continue.
            reason = "muted" if self.muted else "quiet" if self.quiet else "superseded"
            self.log(dict(type="assist.dropped", utterance_id=held.uid, decision="hold", reason=reason))
        elif result:
            held.asked = held.joined = True  # Its words now belong to this utterance: never sent, never revised.
            turn.prefix, turn.held_once = held.text + " ", True
            self.lines = deque((line for line in self.lines if line[0] != held.uid), maxlen=self.lines.maxlen)
            self._decision(turn, "joined", "trailing_word", turn.prefix + text, held_utterance_id=held.uid)
        return turn.prefix + text

    async def _release_handover(self, turn):
        if turn.waiting_say:
            (decision, rid), turn.waiting_say = turn.waiting_say, None
            await self._say(turn, decision, turn.revision, rid)
        if turn.waiting_handover is not None:
            after, turn.waiting_handover = turn.waiting_handover, None
            await self._handover(turn, after or None, granted=True)

    def _decision(self, turn, kind, reason, query="", **fields):
        event = dict(type="assist.decision", utterance_id=turn.uid, decision=kind, query=query, reason=reason, **fields)
        if (self.audit == "shadow" and kind in ("delegate", "quiet", "resume", "inject", "confirmed", "leave", "answer")
                and (kind not in ("leave", "answer") or turn.separate_ms is None)):
            turn.separate_outcome = {"delegate": "tool", "inject": "say", "confirmed": "leave",
                                     "answer": "leave"}.get(kind, kind)
            turn.separate_ms = (self.clock() - turn.shadow_start) * 1000
        self._notify(event)

    def _notify(self, event):
        self.log(event)
        if self.on_decision:
            try:
                result = self.on_decision(dict(event, user_name=self.user_name))
                if isawaitable(result):
                    self._start(result)
            except Exception as error:
                self.log(dict(type="assist.error", error=str(error)))

    async def _transform(self, name, text, *args, **kwargs):
        try:
            result = getattr(self, name)(text, *args, **kwargs)
            return await result if isawaitable(result) else result
        except Exception as error:
            self.log(dict(type="assist.warning", hook=name, error=str(error)))
            return text

    async def _wrap(self, query, turn):
        if not self.request_wrapper:
            return query
        context = dict(utterance_id=turn.uid if turn else None, latest=turn.text if turn else "",
                       conversation=[line for _, line in self.lines], profile=self.profile, user_name=self.user_name)
        if turn and self._unchecked_call:
            context["voice_reply"] = self._said(turn)
        return await self._transform("request_wrapper", query, context)

    async def _consult(self, turn, text, lines, promised=None):
        cid = self._steerable(turn)
        original = (self.running[cid][1] if cid in self.running
                    else self.turns[cid.removeprefix(PENDING)].decision.query if cid else "")
        context = consult_context(text, lines, camera=self.camera, quiet=self.quiet, attention=self._attentive(turn),
                                  promised=promised["text"] if promised else None, running=original or None)
        reason = self._classify(turn, promised) if promised else "supervisor"
        cut = promised and promised["reason"] != "completed"
        if promised and (cut or not self.decider or reason == "decline-or-deflect" or HANDOFF.search(promised["text"])):
            decision = Decision("delegate", text)
        else:
            offered = tuple(kind for kind in STEERING if getattr(self, "on_" + kind)) if cid else ()
            decision = await consult(self.decider, context, self.supervisor_options, profile=self.profile,
                                     offered=offered)
        if promised and decision.decision == "leave":
            decision = Decision("delegate", text)
        await self._execute(turn, Consultation(decision, reason, text, promised, cut, cid, original))

    def _steerable(self, turn):
        """The latest running call for an earlier utterance, in a call whose integrator can steer or cancel."""
        if (not (self.on_steer or self.on_cancel) or self.speak != "always" or self.audit != "separate"
                or self.muted or self.quiet):
            return None
        order = list(self.turns)
        earlier = set(order[:order.index(turn.uid)]) if turn.uid in order else set()
        # A call without a known utterance (the voice asked by itself, or its utterance was evicted) counts as earlier.
        cid = next((cid for cid, (request, _) in reversed(self.running.items())
                    if request.utterance_id in earlier or request.utterance_id not in order), None)
        # A hand-over that is on its way to the agent counts: "never mind" often comes within its first second.
        sent = next((uid for uid in reversed(order) if uid in earlier and self._sent(self.turns[uid])), None)
        return cid or (sent and PENDING + sent)

    @staticmethod
    def _sent(turn):
        return turn.handed_over and turn.asked and not turn.dispatched and turn.decision is not None

    async def _arrived(self, uid):
        """The call that a hand-over became, once the agent has it. It takes about a second."""
        for _ in range(30):
            if cid := next((cid for cid, (request, _) in self.running.items() if request.utterance_id == uid), None):
                return cid
            if not self._sent(self.turns.get(uid) or Turn(uid, 0)) or self._closed:
                break
            await asyncio.sleep(.1)
        return None

    async def _hook(self, name, *args):
        try:
            result = getattr(self, name)(*args)
            return await result if isawaitable(result) else result
        except Exception as error:
            self.log(dict(type="assist.warning", hook=name, error=str(error)))

    async def _abandon(self, cid):
        """Withdraw a running call: whatever its agent still returns is dropped (see _respond)."""
        request, _ = self.running.pop(cid)
        self.abandoned.add(cid)
        self.lines.append((None, "[backend request cancelled]"))
        await self._send("sage.cancel", target=cid)  # The server neither waits for the result nor reports a timeout.
        if self.on_cancel:  # After the server knows: a slow hook must not keep the call alive.
            await self._hook("on_cancel", request)

    async def _steer(self, turn, result):
        kind, text, cid = result.decision.decision, result.decision.query, result.running
        if cid.startswith(PENDING):
            cid = await self._arrived(cid.removeprefix(PENDING)) or cid
        if self._closed or self.muted or self.quiet or self.speak != "always":
            # The session changed while the supervisor was thinking: as at any decision that comes too late.
            reason = "muted" if self.muted else "quiet" if self.quiet else "superseded"
            self.log(dict(type="assist.dropped", utterance_id=turn.uid, decision=kind, reason=reason))
            return
        if cid not in self.running:
            # The call finished while the supervisor was thinking: its answer is on its way and cannot change. A
            # change is asked afresh with the request it changes; a withdrawal has nothing left to withdraw.
            late = (Decision("delegate", text, result.decision.form) if kind == "steer"
                    else Decision("delegate", result.text) if result.promised else Decision("leave"))
            return await self._execute(turn, replace(result, decision=late, reason="call_finished", running=None))
        request, original = self.running[cid]
        self._decision(turn, kind, result.reason, text, call_id=cid, **(dict(text=text) if kind == "steer" else {}))
        # No hand-over and no promise retry for these words, and they do not end a reading of the answer. A
        # revision of them is judged again.
        turn.steered = True
        if kind == "cancel":
            return await self._abandon(cid)
        if await self._hook("on_steer", request, text):
            return
        if cid in self.abandoned or self._closed or self.muted or turn.text != result.text:
            return  # Withdrawn, muted or reworded during the hook: nothing to ask again for these words.
        if cid in self.running:  # Not if the call finished during the hook: that answer is already out.
            await self._abandon(cid)
        # The agent could not take the change: ask again, with the change, on behalf of the new utterance.
        turn.steered = False
        turn.decision = Decision("delegate", text, request.form)
        self._decision(turn, "delegate", "steer_restart", turn.decision.query, call_id=cid)
        await self._handover(turn)

    async def _handover(self, turn, after=None, granted=False):
        if self.turns.get(turn.uid) is not turn or (turn.asked and not after):
            return
        # While the model may not speak (speak "never" / "when_addressed"), nothing goes to the agent
        # unprompted (a meeting must not act on its own): the hand-over waits for this turn's grant.
        if self.speak != "always" and not granted and not turn.granted and turn.held not in self.grants:
            turn.waiting_handover = after or ""
            self._decision(turn, "held", "awaiting_grant", turn.decision.query)
            return
        turn.asked = True
        turn.after = after
        condition = dict(unless_replied_after=after) if after else dict(unless_replied=True)
        if turn.personal or self._unchecked_call:
            # In a call every hand-over reaches the agent, a retry after a promise or a cut reply included:
            # no reply covers it, and it keeps the default lifetime, which must outlast a reply to the next
            # utterance. The answer is compared with the voice's reply before it is spoken.
            condition = {}
        elif turn.uid != self.current:
            condition["ttl_ms"] = 2000
        try:
            revision = turn.revision
            query = await self._wrap(turn.decision.query, turn)
            if self.audit == "merged" and (self.muted or turn.dispatched or revision != turn.revision
                                           or self.turns.get(turn.uid) is not turn):
                turn.asked = turn.dispatched
                return
            turn.handed_over = True
            await self._send("sage.handover", utterance_id=turn.uid, query=query, **condition)
        except Exception:
            turn.asked = False
            raise

    def _classify(self, turn, reply, *, covered=False):
        abilities = self.profile.abilities if self.profile else ""
        return classify_reply(reply["text"], turn.text, abilities, covered=covered)

    def _review(self, turn, reply, *, transcript=False):
        if self.muted or self.audit == "merged":
            return
        kind = self._classify(turn, reply)
        if kind == "fabrication-risk":
            self._schedule_check(turn, reply, kind)
        elif (not transcript and self.promises and not turn.asked and not turn.personal and not turn.echo and not turn.steered
              and kind in ("promise", "decline-or-deflect")):  # A personal request is already with the agent.
            self._separate(turn, self._promise(turn, reply))

    async def _promise(self, turn, reply):
        # The interruption may already have moved current to another speaker.
        if reply["reason"] != "completed":
            await self._consult(turn, turn.text or reply["text"], [], reply)
            return
        await asyncio.sleep(self.promise_delay)
        if not self.muted and not turn.asked and not turn.echo and not turn.steered and turn.uid == self.current:
            await self._consult(turn, turn.text or reply["text"], [line for _, line in self.lines], reply)

    def _schedule_check(self, turn, reply, reason):
        rid = reply["reply_id"]
        if self.checks and self.decider and rid not in turn.checked:
            query = turn.decision.query if turn.decision and turn.decision.decision == "delegate" else turn.text
            turn.checked.intersection_update(turn.replies)
            turn.checked.add(rid)
            query = query or "Verify this claim about the user's data."
            self._decision(turn, "check", reason, query)
            self._separate(turn, self._check(turn, reply, query))

    async def _resolve(self, rid):
        # Coverage can precede the end of a multi-unit reply.
        if rid not in self.covered or rid not in self.replies:
            return
        turn = self.covered.pop(rid)
        reply = self.replies[rid]
        # Even an empty model fragment can cover a conditional wire command.
        fragment = self._unchecked_call and reply.get("source", {}).get("kind") == "model"
        if self.muted or not (reviewable(reply) or fragment):
            return
        await self._covered_reply(turn, reply)

    async def _covered_reply(self, turn, reply):
        cut = self._unchecked_call and reply["reason"] != "completed"
        if cut or self.audit == "merged":
            if turn.dispatched or not turn.decision:
                return
            rid = reply["reply_id"]
            if rid in turn.handled:
                return
            kind = self._classify(turn, reply, covered=True)
            promise = self.promises and kind in ("promise", "decline-or-deflect")
            if cut or promise:
                turn.handled.add(rid)
                # The conditional command never ran. Retain the original query.
                reason = kind if promise and reply["text"].strip() else reply["reason"]
                self._decision(turn, "retry", reason if cut else "promise", turn.decision.query)
                await self._handover(turn, rid)
            elif self._unchecked_call:
                self._decision(turn, "covered", "model_replied", turn.decision.query, reply_id=rid)
            elif turn.audit_context and turn.audited_reply != rid:
                turn.asked = False
                self._audit(turn, reply)
            return
        # A later item can cover the command while an earlier promise is still outstanding.
        for rid, item in turn.replies.items():
            if rid in turn.handled:
                continue
            kind = self._classify(turn, item, covered=item is reply)
            if self.promises and kind in ("promise", "decline-or-deflect"):
                turn.handled.add(rid)
                self._decision(turn, "retry", kind, turn.decision.query)
                await self._handover(turn, next(reversed(turn.replies)))
                return
        kind = self._classify(turn, reply, covered=True)
        if self._unchecked_call:
            if turn.decision:
                self._decision(turn, "covered", "model_replied", turn.decision.query, reply_id=reply["reply_id"])
        elif kind in ("answer", "fabrication-risk"):
            self._schedule_check(turn, reply, kind)

    async def _filter_result(self, text):
        # Opt in by naming the parameter. Existing one-argument filters still work.
        try:
            parameters = signature(self.result_filter).parameters
        except (TypeError, ValueError):
            parameters = {}
        if "user_name" in parameters:
            return await self._transform("result_filter", text, user_name=self.user_name)
        return await self._transform("result_filter", text)

    async def _check(self, turn, reply, query):
        if not self.checks:
            return
        request = Request("check_" + reply["reply_id"], check_question(query, reply["text"]), turn.uid,
                          frames=self._frames(turn), profile=self.profile)
        fields = dict(utterance_id=turn.uid, call_id=request.call_id)
        self.log(dict(type="assist.check_started", query=query, answer=reply["text"], **fields))
        try:
            confirmed, correction = check_verdict(await answer(self.decider, request, CHECK, self.check_options))
        except Exception:
            self.log(dict(type="assist.check", confirmed=False, correction="", **fields))
            raise
        if correction and self.result_filter:
            correction = await self._filter_result(correction)
        await self._execute(turn, CheckResult(reply, query, confirmed, correction, fields))

    def _early(self, turn):
        if (self.early_handoff and self.agent and turn.text and not turn.asked and not turn.early
                and not self.muted and not self.quiet and HANDOFF.search(turn.partial)):
            turn.early = self._start(self._early_answer(turn, turn.text))

    async def _early_answer(self, turn, text):
        query = await self._wrap(text, turn)
        request = Request("early_" + turn.uid, query, turn.uid, frames=self._frames(turn), profile=self.profile)
        self._decision(turn, "early", "handoff", query)
        self.log(dict(type="assist.early", utterance_id=turn.uid, query=text))
        return await self.agent(request)

    @staticmethod
    def _said(turn):
        """What the voice model finished saying in reply to this utterance (results and injects are not kept)."""
        texts = [reply["text"].strip() for reply in turn.replies.values() if reply["reason"] == "completed"]
        return " ".join(text for text in texts if text)

    async def _repeats(self, turn, cid, reply):
        """In a call, withdraw an answer to our hand-over that the voice has already given."""
        if turn.active and self._unchecked_call:
            # The agent can be done while the voice is still answering the same words (the server asks it at
            # once, also during a reply). The server would keep the result until that reply ends anyway; only
            # then is there a complete reply to compare it with.
            try:
                await asyncio.wait_for(turn.ended.wait(), 90)
            except asyncio.TimeoutError:
                pass
        said = self._said(turn)
        if not (said and self.decider and self._unchecked_call) or self.muted:
            return False  # Nothing to compare: the result is not delayed.
        # The question is the transcript and nothing else. Without one, or after a filler, a promise or
        # a refusal, the answer is spoken without asking the decider.
        abilities = self.profile.abilities if self.profile else ""
        if await adds_to_reply(self.decider, turn.text, said, reply, self.supervisor_options, abilities=abilities):
            return False
        if not self._unchecked_call or self.muted:
            return False
        query = turn.decision.query if turn.decision else turn.text
        self._decision(turn, "confirmed", "backend_agrees", query, call_id=cid)
        self.lines.append((None, "[backend confirmed the model's answer]"))
        # Abandon the call, so that the server neither waits for its result nor reports a timeout.
        await self._send("sage.cancel", target=cid)
        return True

    async def _respond(self, request, early, turn, wrapped):
        cid = request.call_id
        try:
            plain = turn.decision.query if wrapped and turn.decision else request.query  # as asked, before any wrapper
            if not early and not wrapped and self.request_wrapper:
                request = replace(request, query=await self._wrap(request.query, turn))
            if not early:  # An early answer was asked for under another id: it cannot be steered.
                self.running[cid] = (request, plain)
            try:
                reply = await (early or self.agent(request))
            finally:
                self.running.pop(cid, None)
            if self.result_filter and cid not in self.abandoned:
                reply = await self._filter_result(reply)
        except Exception as error:
            if cid in self.abandoned:  # A withdrawn call owes no answer, so its failure is none either.
                self.abandoned.discard(cid)
                return
            self.log(dict(type="assist.error", call_id=request.call_id, error=str(error)))
            await self._output(request.call_id, dict(error="The agent did not answer."))
            return
        if cid in self.abandoned:
            self.abandoned.discard(cid)
            return
        if wrapped and await self._repeats(turn, request.call_id, reply):
            return
        self.observe_agent_answer(await self._return(turn, request.call_id, request.utterance_id, reply, request.form))

    async def _output(self, cid, output):
        item = wire.output_item(cid, output)
        await self._send(wire.CONVERSATION_ITEM_CREATE, item=item)

    def _separate(self, turn, coro):
        task = self._start(coro)
        if self.audit == "shadow":
            turn.shadow_tasks.add(task)
            task.add_done_callback(turn.shadow_tasks.discard)

    def _audit(self, turn, reply):
        if self.muted or not turn.text:
            return
        profile = asdict(self.profile) if self.profile else dict(
            agent=dict(name=self.names[0] if self.names else "", aliases=list(self.names[1:])),
            context="meeting" if self.speak != "always" else "call", abilities="")
        profile.update(speak=self.speak, attention=self._attentive(turn))
        rid = turn.audited_reply = reply["reply_id"] if reply else None
        words = reply["text"] if reply else turn.partial
        if turn.speaking:
            words += " (in progress)"
        elif reply and reply["reason"] != "completed":
            words += " (cut off)"
        context = dict(turn.audit_context, profile=profile, quiet=self.quiet, reply=words,
                       granted=turn.granted or turn.held in self.grants, camera=self.camera)
        self._start(self._merged(turn, context, turn.revision, rid))

    def _valid(self, turn, revision, rid):
        return (not self.muted and self.turns.get(turn.uid) is turn and bool(turn.text)
                and turn.revision == revision
                and (self.audit == "shadow" or turn.audited_reply == rid == next(reversed(turn.replies), None)))

    async def _merged(self, turn, context, revision, rid):
        started = self.clock()
        error = None
        try:
            decision = await evaluate(self.auditor, context, self.audit_options)
        except Exception as exc:
            error = type(exc).__name__
            decision = Decision("leave")
        elapsed = (self.clock() - started) * 1000
        await self._execute(turn, AuditResult(decision, context, revision, rid, elapsed, error))

    async def _audit_decision(self, turn, result):
        decision, context = result.decision, result.context
        revision, rid = result.revision, result.rid
        elapsed, error = result.elapsed, result.error
        self.log(dict(type="assist.audit", utterance_id=turn.uid, reply_id=rid,
                      outcome=decision.decision, latency_ms=elapsed, error=error))
        if not self._valid(turn, revision, rid):
            return None
        if self.audit == "shadow":
            # Observe real work, including any checker already scheduled. Never
            # make the current path wait for the experimental endpoint.
            while turn.shadow_tasks:
                done, _ = await asyncio.wait(turn.shadow_tasks)
                turn.shadow_tasks.difference_update(done)
            if rid not in turn.shadow_logged and self._valid(turn, revision, rid):
                turn.shadow_logged.add(rid)
                self._notify(dict(type="assist.audit_shadow", utterance_id=turn.uid,
                                  revision=revision, reply_id=rid,
                                  separate=turn.separate_outcome, merged=decision.decision,
                                  separate_ms=turn.separate_ms or 0, merged_ms=elapsed, error=error))
            return None
        # Conditional handovers can go out while the voice is still speaking.
        if turn.asked or (turn.speaking and not (self._unchecked_call and decision.decision == "tool")):
            return None
        text = context["latest"]
        if decision.decision == "leave":
            personal = self.personal_handover and personal_request(text, context["profile"]["abilities"])
            if error and personal and (self.speak == "always" or context["granted"] or addressed(text, self.names)):
                decision = Decision("tool", text)
            elif (not error and rid and self.promises
                  and self._classify(turn, turn.replies[rid], covered=follow_up(text)) in (
                      "promise", "decline-or-deflect")):
                if turn.replies[rid]["reason"] == "completed":
                    await asyncio.sleep(self.promise_delay)
                    if turn.asked or not self._valid(turn, revision, rid):
                        return None
                decision = Decision("tool", text)
        return decision

    def _consult_current(self, turn, result):
        # Separate consultations historically follow the words, including a
        # revision back to the same text. A cut promise can outlive its turn.
        promised = result.promised
        if promised and not result.cut and turn.uid != self.current:
            return False
        latest = turn.text or (promised and promised["text"])
        return not self.muted and result.text == latest and not turn.asked

    async def _execute(self, turn, result: Consultation | AuditResult | CheckResult | Grant | AgentCall):
        """Apply one outcome inline, retaining the freshness contract of its source."""
        if isinstance(result, Grant):
            return await self._grant(turn, result)
        if isinstance(result, AgentCall):
            return await self._dispatch(turn, result)
        if isinstance(result, CheckResult):
            return await self._apply_check(turn, result)

        merged = isinstance(result, AuditResult)
        if merged:
            if result.decision.decision not in ("leave", "say", "tool", "quiet", "resume"):
                return
            decision = await self._audit_decision(turn, result)
            if decision is None:  # Stale or shadow.
                return
            reason = "audit_error" if result.error else "audit"
            rid, revision = result.rid, result.revision
            promised = None
        else:
            offered = STEERING if result.running else ()  # consult() already refused a kind that was not offered.
            if result.decision.decision not in ("leave", "answer", "delegate", "quiet", "resume", *offered):
                return
            if not self._consult_current(turn, result):
                return
            if result.decision.decision in offered:
                return await self._steer(turn, result)
            decision, reason, promised = result.decision, result.reason, result.promised
            if turn.prefix and decision.decision in ("leave", "answer") and not promised:
                # The first half was already judged to need the backend. A joined
                # request never ends with nobody answering.
                decision, reason = Decision("delegate", turn.text), "joined"

        kind = decision.decision
        if merged and self._unchecked_call and kind == "say":
            self._log_say_drop(turn, rid, "call_mode")
            return
        self._decision(turn, kind, reason, decision.query)
        if merged:
            granted = turn.granted or turn.held in self.grants
            if kind == "leave" or (turn.uid != self.current and (kind != "tool" or not granted or self.quiet)):
                return
        change_quiet = kind in ("quiet", "resume") or (self.quiet and (merged or kind == "delegate"))
        if turn.uid == self.current and change_quiet:
            self.quiet = kind == "quiet"
            if self.quiet:
                self._attention_turn = None
            await self._send("sage.quiet", on=self.quiet)
            await self._wake(turn)

        # Separate decisions may grant before handing over. Merged tools
        # reserve their handover first, then wake to release it.
        if merged:
            if turn.asked or not self._valid(turn, revision, rid):
                return
        elif not promised and kind in ("delegate", "answer"):
            turn.decision = decision
            await self._wake(turn)

        await self._act(turn, result, decision)

    async def _act(self, turn, result, decision):
        """Carry out a decision. A held hand-over re-enters here when it is released."""
        kind, merged = decision.decision, isinstance(result, AuditResult)
        rid, revision, promised = (result.rid, result.revision, None) if merged else (None, None, result.promised)
        if kind in ("delegate", "tool"):
            if not merged and not self._consult_current(turn, result):
                return
            if self._hold(turn, result):
                return
            if promised or (merged and rid):
                reply_id = promised["reply_id"] if promised else rid
                if reply_id in turn.handled:
                    return
                turn.handled.add(reply_id)
            turn.decision = Decision("delegate", decision.query) if merged else decision
            if merged:
                await self._handover(turn, rid)
                await self._wake(turn)
            elif turn.replies and not promised and turn.granted and self.speak != "always":
                turn.asked = True
                await self._covered_reply(turn, next(reversed(turn.replies.values())))
            else:
                await self._handover(turn, next(reversed(turn.replies)) if promised else None)
        elif kind == "leave" and not promised and turn.waiting_handover is None:
            turn.decision = decision
        elif kind == "say":
            turn.decision = Decision("answer", decision.query)
            await self._wake(turn)
            if not self._valid(turn, revision, rid) or turn.asked:
                self._log_say_drop(turn, rid, "superseded")
                return
            if self.speak != "always" and not turn.granted and turn.held not in self.grants:
                self._drop_say(turn, "superseded")
                turn.waiting_say = (decision, rid)
            else:
                await self._say(turn, decision, revision, rid)

    async def _grant(self, turn, result):
        key, reason = result.key, result.reason
        if self.muted or self.quiet or key in self.grants:
            return
        if reason is None:
            remember(self.grants, key, True)
            await self._send("response.create", sage=dict(held_id=key))
            return
        if self.attention_s:
            self._attention_turn = turn.uid
            self._attention_overlap = 0
            self._attention_end = turn.end if turn.end is not None else turn.start
        remember(self.grants, key, True)
        turn.grant_sent = True
        self._decision(turn, "grant", reason)
        abilities = self.profile.abilities if self.profile else ""
        if (not turn.asked and turn.waiting_handover is None and self.personal_handover
                and personal_request(turn.text, abilities)):
            # A lookup of the owner's own data: hand over BEFORE granting, so the voice model delegates
            # instead of answering from its own head (the LLM decision arrives ~1-2 s after it starts talking).
            turn.decision = Decision("delegate", turn.text)
            self._decision(turn, "delegate", "personal-request", turn.text)
            await self._handover(turn, granted=True)
        # Without a held reply (the voice did not want to speak) a plain grant lets it answer at its next free second.
        await self._send("response.create", sage=dict(held_id=turn.held) if turn.held else {})
        await self._release_handover(turn)

    async def _dispatch(self, turn, result):
        # Only merged mode rejects distinct call IDs for the same turn.
        cid, uid, query, event = result.cid, result.uid, result.query, result.event
        if turn:
            if self.audit == "merged" and turn.dispatched:
                await self._output(cid, dict(error="Already requested for this utterance"))
                return
            turn.dispatched = turn.asked = True
            if self.audit == "merged":
                turn.waiting_handover = None
                self._drop_say(turn, "dispatched")
        self.lines.append((None, f"[asked backend: {query}]"))
        wrapped = turn and turn.handed_over and (event.get("sage") or {}).get("origin") == "handover"
        self.calls[cid] = turn if wrapped else None  # answer_call compares the answer to a hand-over too
        if self.agent:
            form = turn.decision.form if turn and turn.decision else "short"
            early = turn.early if turn else None
            request = Request(cid, query, uid, form, self._frames(turn), self.profile)
            if turn:
                turn.early = None
            self._start(self._respond(request, early, turn, wrapped))

    async def _apply_check(self, turn, result):
        # Checks belong to the original reply even after a transcript revision.
        reply, query = result.reply, result.query
        confirmed, correction, fields = result.confirmed, result.correction, result.fields
        self.log(dict(type="assist.check", confirmed=confirmed, correction=correction, **fields))
        if confirmed:
            self._decision(turn, "confirmed", "answer_check", query)
            self.lines.append((None, "[backend confirmed the model's answer]"))
        if correction and self.checks and not self.muted:
            self._decision(turn, "inject", "correction", query)
            self.lines.append((None, f"[backend corrected: {correction}]"))
            await self._send("sage.inject", query=query, content=correction, utterance_id=turn.uid,
                             correction_of=reply["reply_id"])

    async def _say(self, turn, decision, revision, rid):
        if self._unchecked_call:
            self._log_say_drop(turn, rid, "call_mode")
            return
        content = await self._filter_result(decision.query) if self.result_filter else decision.query
        content = content and self._shape(None, turn.uid, content)
        if rid is None and (turn.granted or turn.held in self.grants):
            self._log_say_drop(turn, rid, "awaiting_voice")
            return
        if (not content or not self._valid(turn, revision, rid) or turn.asked or turn.speaking
                or self.quiet or turn.uid != self.current):
            self._log_say_drop(turn, rid, "invalid_say")
            return
        # A genuine model reply can still race an answer inject. Its completion
        # deserves a review, unlike a reply sourced from the inject itself.
        turn.injected = True
        fields = dict(correction_of=rid) if rid else {}
        self._decision(turn, "inject", "correction" if rid else "answer", turn.text)
        await self._send("sage.inject", query=turn.text, content=content, utterance_id=turn.uid, **fields)
