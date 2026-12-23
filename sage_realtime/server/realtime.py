"""OpenAI Realtime adapter. See docs/protocol/README.md for sage.2."""
from __future__ import annotations

import asyncio
import base64
import json
import time
from uuid import uuid4

import numpy as np

from .. import echo
from .app import SessionDriver, command, reservation
from .auth import accept_socket, access_token

IN_RATE = 24000          # Realtime audio, both directions
AEC3_DELAY = 224         # measured native latency at IN_RATE
MODEL_RATE = 16000
MAX_RESULT_CHARS = 700


class Resampler:
    """24 kHz -> 16 kHz, streaming (up 2, low-pass FIR, down 3)."""

    def __init__(self, taps: int = 97):
        n = np.arange(taps) - (taps - 1) / 2
        cutoff = 7600 / 48000                          # cycles per sample at 48 kHz
        h = 2 * cutoff * np.sinc(2 * cutoff * n) * np.kaiser(taps, 8.0)
        self.h = (h / h.sum() * 2).astype(np.float64)   # x2: zero-stuffing halves the level
        self.history = np.zeros(taps - 1)
        self.phase = 0                                  # index (in 48 kHz samples) of the next output, relative to the next block

    def __call__(self, x: np.ndarray) -> np.ndarray:
        up = np.zeros(2 * len(x))
        up[::2] = x
        y = np.convolve(np.concatenate([self.history, up]), self.h, mode="valid")
        self.history = np.concatenate([self.history, up])[-(len(self.h) - 1):]
        out = y[self.phase :: 3]
        self.phase = (self.phase - len(y)) % 3
        return out.astype(np.float32)


def _event(kind: str, /, **fields) -> str:
    return json.dumps(dict(type=kind, **fields), ensure_ascii=False)


CAPABILITIES = ["playback_ack", "speak_control", "context_seed", "frames_clear", "idle_warning", "commands", "handover", "quiet", "mute", "inject", "units", "replies", "utterances"]


def _sage_view(service, max_seconds: int | None = None) -> dict:
    capabilities = CAPABILITIES + (["assist_hosted"] if getattr(service, "reference", None) else [])
    if echo.available():
        capabilities.extend(["echo_cancel", "cleaned_audio"])
    return dict(protocol="sage.2", assists=["server", "client"], capabilities=capabilities, max_session_seconds=max_seconds or service.cfg["max_session_seconds"], idle_seconds=service.cfg["idle_seconds"])


def _created(service):
    return dict(type="realtime", object="realtime.session", model="sage-interaction", sage=_sage_view(service))


def _settings(session: dict) -> dict:
    """speak / names from session.update: {"sage": {"speak": "never"|"when_addressed"|"always",
    "names": [...]}}; turn_detection.create_response = false means "never" unless speak is given."""
    sage = session.get("sage", {})
    legacy = session.get("turn_detection") or {}
    nested = ((session.get("audio") or {}).get("input") or {}).get("turn_detection") or {}
    if not isinstance(legacy, dict) or not isinstance(nested, dict):
        return dict(assists=None)
    detection = {**legacy, **nested}
    if not isinstance(sage, dict):
        return dict(assists=None)
    out = dict(sage)
    if "interrupt_response" in detection:
        out["interrupt_response"] = detection["interrupt_response"]
    if "speak" not in out and isinstance(detection.get("create_response"), bool):
        out["speak"] = "always" if detection["create_response"] else "never"
    return out


async def function_output(driver, item):
    await driver.queue.put(dict(type="function_output", item=item))


def apply_function_output(driver, item):
    call = driver.dialogue.pending.get(item.get("call_id"))
    if call is None:
        return
    task_id, query = item["call_id"], call
    status, content = "ok", ""
    try:
        value = json.loads(item.get("output") or "{}")
    except json.JSONDecodeError:
        value = {"reply": str(item.get("output"))}
    if isinstance(value, dict) and value.get("reply"):
        content = str(value["reply"])
    else:
        status = "error"
        content = str((value or {}).get("error") or "The agent did not answer.") if isinstance(value, dict) else "The agent did not answer."
    content = " ".join(content.replace("*", "").replace("#", "").split())[:MAX_RESULT_CHARS]
    driver.dialogue.offer(task_id, query, content, status)
    if driver.hosted and driver.transport.realtime:
        driver.hosted.assist.observe_agent_answer(content)
    driver.trace.event("backend", dict(type="agent_answer", task_id=task_id, status=status, content=content))


class RealtimeEvents:
    """Encode one ordered sage.2 stream for a socket or local subscriber."""

    def __init__(self, session_id, voice, tools, rate=IN_RATE):
        self.session_id, self.voice, self.tools, self.rate = session_id, voice, tools, rate
        self.response: str | None = None                # id of the reply being sent
        self.playout_response: str | None = None      # last audio may outlive response.done
        self.item: str | None = None
        self.text = ""
        self.counter = 0

    def _id(self, prefix: str) -> str:
        self.counter += 1
        return f"{prefix}_{self.session_id}_{self.counter}"

    def _session_view(self, sage):
        return dict(type="realtime", object="realtime.session", id=self.session_id, model="sage-interaction", sage=sage,
                    output_modalities=["audio"], audio=dict(input=dict(format=dict(type="audio/pcm", rate=self.rate), turn_detection=dict(
                        type="server_vad", interrupt_response=sage.get("interrupt_response", True))),
                                                            output=dict(format=dict(type="audio/pcm", rate=IN_RATE), voice=self.voice)),
                    tools=self.tools)

    async def dispatch(self, call_id, query, sage):
        response, item = self._id("resp"), self._id("fc")
        await self._out("response.created", response=dict(id=response, object="realtime.response", status="in_progress", output=[]))
        fields = dict(call_id=call_id, name="ask_agent", arguments=json.dumps(dict(request=query), ensure_ascii=False), sage=sage)
        await self._out("response.function_call_arguments.done", response_id=response, item_id=item, output_index=0, **fields)
        call = dict(id=item, type="function_call", status="completed", **fields)
        await self._out("response.output_item.done", response_id=response, output_index=0, item=call, sage=sage)
        await self._out("response.done", response=dict(id=response, object="realtime.response", status="completed", output=[call]))

    # ---- outgoing ------------------------------------------------------------------
    async def _open(self, reply_id) -> None:
        self.response, self.item, self.text = self._id("resp"), reply_id, ""
        await self._out("response.created", response=dict(id=self.response, object="realtime.response", status="in_progress", output=[]))
        await self._out("response.output_item.added", response_id=self.response, output_index=0,
                        item=dict(id=self.item, type="message", role="assistant", status="in_progress", content=[]))

    async def _close(self, status: str) -> None:
        if self.response is None:
            return
        r, i = self.response, self.item
        if status == "completed" and self.text:
            await self._out("response.output_audio.done", response_id=r, item_id=i, output_index=0, content_index=0)
            await self._out("response.output_audio_transcript.done", response_id=r, item_id=i, output_index=0, content_index=0, transcript=self.text.strip())
        await self._out("response.done", response=dict(id=r, object="realtime.response", status=status,
                                                       output=[dict(id=i, type="message", role="assistant", content=[dict(type="output_audio", transcript=self.text.strip())])]))
        self.response = self.item = None
        self.text = ""

    async def encode(self, message: dict, units: bool) -> None:
        kind = message["type"]
        if kind == "interrupt":
            response = self.response or self.playout_response
            self.playout_response = None
            await self._out("output_audio_buffer.cleared", response_id=response, epoch=message["epoch"], reason=message["reason"])
        elif kind == "audio" and self.response is not None:
            self.playout_response = self.response
            pcm = (np.clip(message["samples"], -1, 1) * 32767).astype("<i2").tobytes()
            await self._out("response.output_audio.delta", response_id=self.response, item_id=self.item, output_index=0, content_index=0,
                            delta=base64.b64encode(pcm).decode())
        elif kind == "unit":
            if units:
                keys = ("n", "input_seq", "source", "client_samples", "utterance_id", "action", "reply_id", "text",
                        "end_of_turn", "speech_done", "queued_audio_ms", "user_speaking", "voice_ms", "voice_measured",
                        "quiet", "forced", "admitted", "evidence")
                await self._out("sage.unit", **{k: message[k] for k in keys})
            if message["reply_id"] and self.response is None:
                await self._open(message["reply_id"])
            if message["action"] == "speak" and message["text"]:
                self.text += message["text"]
                await self._out("response.output_audio_transcript.delta", response_id=self.response, item_id=self.item,
                                output_index=0, content_index=0, delta=message["text"])
        elif kind == "session.updated":
            receipt = dict(event_id=message["event_id"]) if "event_id" in message else {}
            await self._out(kind, session=self._session_view(message["session"]["sage"]), **receipt)
        elif kind.startswith("sage."):
            if kind == "sage.reply.done":
                await self._close("completed" if message["reason"] == "completed" else "cancelled")
            await self._out(kind, **{k: v for k, v in message.items() if k != "type"})
            if kind == "sage.utterance" and message.get("source") != "text":
                uid = message["utterance_id"]
                if "ended_seq" in message:
                    await self._out("input_audio_buffer.speech_stopped", item_id=uid, audio_end_ms=message["ended_seq"] * 1000)
                    await self._out("input_audio_buffer.committed", item_id=uid, previous_item_id=None)
                else:
                    await self._out("input_audio_buffer.speech_started", item_id=uid, audio_start_ms=(message["started_seq"] - 1) * 1000)
        elif kind == "heard":
            await self._out("conversation.item.input_audio_transcription.completed", item_id=message["utterance_id"], content_index=0, transcript=message["text"])
        elif kind == "error":
            receipt = dict(event_id=message["event_id"]) if "event_id" in message else {}
            await self._out("error", error=dict(**receipt, type="invalid_request_error" if "code" in message else "server_error", code=message.get("code", "internal"), message=message.get("message", "")))
        elif kind == "held":
            await self._out("sage.reply_held", held_id=message["id"], utterance_id=message["utterance_id"],
                            held_seq=message["held_seq"], expires_ms=message["expires_ms"], kind=message["kind"],
                            **({"call_id": message["call_id"]} if "call_id" in message else {}))
        elif kind == "held_dropped":
            await self._out("sage.reply_dropped", held_id=message["id"], reason=message["reason"])
        elif kind == "idle_warning":
            await self._out("sage.idle_warning", seconds_left=message["seconds_left"])
        elif kind == "frames_cleared":
            await self._out("sage.frames.cleared", dropped=message["dropped"])
        elif kind == "context_trimmed":
            await self._out("sage.context_trimmed", dropped_items=message["dropped_items"], kept_items=message["kept_items"], kept_tokens=message["kept_tokens"])
        elif kind == "bye":
            await self._close("cancelled")
            reason = {"idle": "idle", "time limit": "max_seconds"}.get(message.get("reason"))
            if reason:
                await self._out("sage.session_ending", reason=reason)
        # ready, supervisor, request, answer: nothing to send in this protocol (requests went out as ask_agent)


class RealtimeConversation(RealtimeEvents):
    realtime = True

    def __init__(self, service, sock, session: dict, client: str):
        audio = (session.get("audio") or {}).get("output") or {}
        voice = audio.get("voice") if audio.get("voice") in service.voices else None
        hello = dict(type="hello", camera=bool(service.cfg["vision"]), record=bool(service.cfg["record_default"]), page=dict(protocol="realtime"))
        if voice:
            hello["voice"] = voice
        q = sock.query_params                           # per-connection options: ?voice=…&supervisor=0&barge=0&echo=0&assist=0
        if q.get("voice") in service.voices:
            hello["voice"] = q["voice"]
        for key in ("supervisor", "barge", "echo"):
            if q.get(key) in ("0", "false", "off"):
                hello[key] = False
        if q.get("record") in ("1", "true", "on"):
            hello["record"] = True
        if q.get("assist") in ("0", "3", "5"):
            hello["assist"] = int(q["assist"])
        if (q.get("max_seconds") or "").isdigit():
            hello["max_seconds"] = int(q["max_seconds"])
        hello["sage"] = _settings(session)
        self.sock = sock
        self.driver = SessionDriver(service, self, hello, client)
        self.event_seq = 1
        self.lock = asyncio.Lock()
        self.first = None
        self.seed_pending: list[tuple[str, str]] = []   # earlier turns sent as items, read in before the next second
        self.heard_any = False
        self.pending_owner = False
        self.pending_input = False
        super().__init__(self.driver.id, self.driver.voice, session.get("tools") or [])
        # Buffer at the capture rate so RMS spans match client_samples across partial appends.
        self.raw_mic = np.empty(0, np.float32)
        self.clean_mic = np.empty(0, np.float32)
        self.cleaned_until = 0
        self.linear = None
        self.aec_tail = np.empty(0, np.float32)
        self.resample = Resampler()
        self.frame: bytes | None = None
        self.seq = 0
        self.driver.trace.event("realtime", dict(type="session", instructions_ignored=bool(session.get("instructions")), tools=[t.get("name") for t in session.get("tools") or []]))

    async def send(self, message):
        if message["type"] == "bye" and self.driver.cleaned_audio:
            async with self.driver.playback_lock:
                playback = self.driver.playback
                if self.driver.cleaned_audio == "aec3" and self.aec_tail.size:
                    # Drain both the incomplete input frame and native output latency.
                    size = IN_RATE // 100
                    pad = 2*size - playback.pending.size
                    await self._cancel(np.zeros(pad, np.float32), pad)
                await self._gap_until(playback.cursor)
        if message["type"] == "audio" and self.response is not None:
            self.driver.trace.played(message["samples"])
        if message["type"] == "request":
            return await self.dispatch(message["task_id"], message["query"], message["sage"])
        await self.encode(message, message["type"] == "unit" and self.driver.units_on)

    async def _out(self, kind: str, /, **fields) -> None:
        async with self.lock:
            self.event_seq += 1
            await self.sock.send_text(_event(kind, seq=self.event_seq, **fields))

    # ---- incoming --------------------------------------------------------------------
    async def _gap_until(self, start):
        if start > self.cleaned_until:
            await self._out("input_audio_buffer.cleaned", client_samples=[self.cleaned_until, start], gap=True)
            self.cleaned_until = start

    async def _emit_cleaned(self, start, samples, **flags):
        await self._gap_until(start)
        if len(samples):
            end = start + len(samples)
            raw = (samples * 32768).astype("<i2").tobytes()
            await self._out("input_audio_buffer.cleaned", client_samples=[start, end],
                            audio=base64.b64encode(raw).decode(), **flags)
            self.cleaned_until = end

    def _linear_output(self, playback, pcm):
        start = playback.cursor
        # Peek before AEC3 consumes its complete frames. The two paths have
        # different framing and share only the timestamped render samples.
        try:
            if self.linear is None:
                self.linear = echo.LinearEcho(IN_RATE)
            far = playback.sent.read(start, start + len(pcm), consume=False)
            samples = self.linear.process(pcm, far)
        except Exception:
            self.linear = None
            return pcm, {"aec": False}
        return samples, {}

    async def _cancel(self, pcm, pad=0):
        playback = self.driver.playback
        pending = playback.pending
        start = playback.cursor - len(pending)
        end = playback.cursor + len(pcm)
        mode = self.driver.cleaned_audio
        if mode == "aec3":
            self.aec_tail = np.concatenate((self.aec_tail, pcm[:len(pcm)-pad]))
        elif mode:
            linear, flags = self._linear_output(playback, pcm)
        failed = False
        try:
            clean = playback.process(pcm, (playback.cursor, end))
        except Exception:
            # Native processing can fail after updating cursor and pending.
            # Recover the whole frame group from the original capture.
            capture = np.concatenate((pending, pcm))
            n = len(capture) // (IN_RATE // 100) * (IN_RATE // 100)
            clean, playback.pending = capture[:n], capture[n:].copy()
            playback.cursor = end
            failed = True
        playback.cursor -= pad
        if mode and mode != "aec3":
            await self._emit_cleaned(end - len(pcm), linear, **flags)
            await self._gap_until(end)
        elif mode == "aec3":
            # Native AEC3 buffers 224 samples at 24 kHz. Discard startup
            # latency and keep the corresponding raw tail for failure recovery.
            offset = max(0, self.cleaned_until + AEC3_DELAY - start)
            if failed:
                await self._emit_cleaned(self.cleaned_until, self.aec_tail, aec=False)
                self.aec_tail = np.empty(0, np.float32)
            else:
                samples = clean[offset:offset + len(self.aec_tail)]
                await self._emit_cleaned(self.cleaned_until, samples)
                # A short native result must not shift later client labels.
                expected = min(playback.cursor, end - len(playback.pending) - AEC3_DELAY)
                missing = max(0, expected - self.cleaned_until)
                await self._gap_until(expected)
                self.aec_tail = self.aec_tail[len(samples) + missing:].copy()
        if pad:
            clean = clean[:-pad]
        raw = (clean * 32768).astype("<i2").tobytes()
        return clean, raw

    async def keep_time(self) -> None:
        """The conversation moves one second at a time as audio arrives. A client that
        stops streaming (typed text only, a paused microphone) would freeze it mid-reply,
        so when no second has arrived for a while, a second of silence is fed in."""
        while True:
            await asyncio.sleep(0.25)
            if time.monotonic() - self.last_second > 1.3:
                self.seq += 1
                self.last_second = time.monotonic()
                await self._flush_seed()
                await self.driver.queue.put(dict(type="audio", seq=self.seq, samples=np.zeros(MODEL_RATE, np.float32), received=self.last_second, filler=True))

    async def receive(self) -> None:
        self.last_second = time.monotonic()
        clock = asyncio.create_task(self.keep_time())
        self.driver.tasks.add(clock)
        try:
            while True:
                if self.first is not None:
                    m, received = self.first
                    self.first = None
                else:
                    m = json.loads(await self.sock.receive_text())
                    received = time.monotonic()
                kind = m.get("type")
                if kind != "input_audio_buffer.append":
                    self.driver.touch()                            # idle = no speech and no client event other than audio
                if kind == "input_audio_buffer.append":
                    raw = base64.b64decode(m.get("audio") or "")
                    pcm = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
                    if pcm.size and not self.heard_any:
                        self.heard_any = True
                        # Apply any pre-audio ownership changes before teeing
                        # even the first partial append.
                        ready = asyncio.Event() if self.driver.hosted or self.pending_input else None
                        await self.driver.queue.put(dict(type="audio_started", ready=ready))
                        if ready:
                            await ready.wait()
                    if not pcm.size:
                        continue
                    async with self.driver.playback_lock:
                        playback = self.driver.playback
                        if isinstance(playback, echo.EchoCanceller):
                            self.raw_mic = np.concatenate((self.raw_mic, pcm))
                            pcm, raw = await self._cancel(pcm)
                            # Drop missing samples at the end of the processed group,
                            # keeping the incomplete frame for the next append.
                            matched = self.clean_mic.size + pcm.size
                            if self.raw_mic.size > matched + playback.pending.size:
                                self.raw_mic = np.concatenate((self.raw_mic[:matched], playback.pending))
                            if not pcm.size:
                                continue
                        else:
                            playback.cursor += len(pcm)
                    if self.pending_owner and self.driver.audio_started and self.driver.queue.empty():
                        self.pending_owner = False
                    if self.pending_owner:
                        await self.driver.queue.put(dict(type="observe_audio", raw=raw))
                    elif self.driver.hosted:
                        self.driver.hosted.assist.observe_audio(raw)
                    self.clean_mic = np.concatenate((self.clean_mic, pcm))
                    while self.clean_mic.size >= IN_RATE:
                        clean, self.clean_mic = self.clean_mic[:IN_RATE], self.clean_mic[IN_RATE:]
                        if isinstance(playback, echo.EchoCanceller):
                            original, self.raw_mic = self.raw_mic[:IN_RATE], self.raw_mic[IN_RATE:]
                            async with self.driver.playback_lock:
                                levels = playback.prepare_levels(clean, original, self.clean_mic.size)
                        else:
                            levels = echo.levels(clean)
                        second = self.resample(clean)
                        self.seq += 1
                        self.last_second = time.monotonic()
                        await self._flush_seed()
                        self.heard_any = True
                        message = dict(type="audio", seq=self.seq, samples=np.clip(second, -1, 1),
                                       levels=levels, received=self.last_second)
                        if self.frame is not None:
                            message["frame"], self.frame = base64.b64encode(self.frame).decode(), None
                        await self.driver.queue.put(message)
                elif kind == "sage.playback":
                    await self.driver.note_playback(m)
                elif kind == "conversation.item.create":
                    await self._item(m.get("item") or {})
                elif kind == "session.update":
                    options = _settings(m.get("session") or {})
                    self.pending_input |= "input" in options
                    if self.driver.reference and not self.heard_any and "assists" in options:
                        # Queue partial audio behind a pipelined switch from client to server.
                        self.pending_owner = True
                    await self.driver.queue.put(dict(type="settings", options=options, event_id=m.get("event_id")))
                elif kind in ("response.cancel", "response.create") or kind.startswith("sage."):
                    await self.driver.queue.put(dict(command(m), received=received))
                elif kind in ("conversation.item.truncate", "input_audio_buffer.commit", "input_audio_buffer.clear"):
                    self.driver.trace.event("realtime", dict(type=kind))
                # anything else: ignored, as the protocol asks
        except Exception as error:
            from .app import _gone

            await self.driver.queue.put(dict(type="stop", reason="left" if _gone(error) else f"{type(error).__name__}"))

    async def _item(self, item: dict) -> None:
        if item.get("type") == "function_call_output":
            await function_output(self.driver, item)
        elif item.get("type") == "message":
            role = item.get("role") or "user"
            texts = [str(p.get("text") or "") for p in item.get("content") or [] if p.get("type") in ("input_text", "text", "output_text") and p.get("text")]
            if texts and (role == "assistant" or not self.heard_any):
                self.seed_pending.append(("assistant" if role == "assistant" else "user", " ".join(texts)[:4000]))     # context, not a message to answer
                return
            for part in item.get("content") or []:
                if part.get("type") == "input_image" and str(part.get("image_url", "")).startswith("data:"):
                    try:
                        self.frame = base64.b64decode(part["image_url"].split(",", 1)[1])
                    except Exception:
                        pass
                elif part.get("type") == "input_text" and part.get("text"):
                    self.last_second = time.monotonic()
                    await self.driver.queue.put(dict(type="text", text=str(part["text"])[:3000], received=time.monotonic()))

    async def _flush_seed(self) -> None:
        if self.seed_pending:
            items, self.seed_pending = self.seed_pending, []
            await self.driver.queue.put(dict(type="seed", items=items, received=time.monotonic()))


async def serve_realtime(service, sock, client: str, allowed) -> None:
    """Handle one /v1/realtime connection (accept, configure, run)."""
    if not allowed(access_token(sock)):
        return await _deny(sock, 401)
    with reservation(service, uuid4().hex) as (admit, _):
        if not admit:
            return await _deny(sock, 503)
        await accept_socket(sock)
        await sock.send_text(_event("session.created", seq=1, session=_created(service)))
        first = None
        session = {}
        try:
            first = json.loads(await asyncio.wait_for(sock.receive_text(), timeout=5))
            received = time.monotonic()
            if first.get("type") == "session.update":
                session = first.get("session") or {}
                first = None
        except asyncio.TimeoutError:
            pass
        conversation = RealtimeConversation(service, sock, session, client)
        service.served += 1
        if first is not None:
            conversation.first = (first, received)
        await conversation.driver.run()


async def _deny(sock, status: int) -> None:
    try:
        from starlette.responses import Response

        response = Response(content=b"", status_code=status)
        # uvicorn adds its own Content-Length to a WebSocket denial; a second one from the
        # Response made clients reject the 503 as "not a valid HTTP response".
        response.raw_headers = [h for h in response.raw_headers if h[0].lower() != b"content-length"]
        await sock.send_denial_response(response)
    except Exception:
        await sock.close(code=1008 if status == 401 else 1013)


class LocalEvents(RealtimeEvents):
    """A second subscriber with its own sequence and units always enabled."""

    def __init__(self, link, service, session_id, voice, rate):
        super().__init__(session_id, voice, [], rate)
        self.link = link
        self.seq = 1
        link.offer(dict(type="session.created", seq=1, session=_created(service)))

    async def _out(self, kind, /, **fields):
        self.seq += 1
        self.link.offer(dict(type=kind, seq=self.seq, **fields))

    async def send(self, message):
        if message["type"] in ("audio", "interrupt"):
            return
        if message["type"] == "request":
            await self.dispatch(message["task_id"], message["query"], message["sage"])
        elif message["type"] == "session.updated":
            receipt = dict(event_id=message["event_id"]) if "event_id" in message else {}
            settings = dict(message["session"]["sage"], units=True)
            await self._out("session.updated", session=self._session_view(settings), **receipt)
        else:
            await self.encode(message, True)
