#!/usr/bin/env python3
"""Live checks of the meeting controls on /v1/realtime (needs a running service
with speech-to-text; best with a short idle_seconds, e.g. 40, for the idle check).

  python tests/realtime_meeting_checks.py ws://127.0.0.1:18080/v1/realtime --question q_capital.wav [--idle]

  capabilities   session.created / session.updated advertise them
  never          a question while speech is not permitted: one sage.reply_held, no audio, no ask_agent
  grant          response.create then lets it answer (audio follows)
  seed           earlier turns sent as items before the audio are remembered
  trimmed        too many earlier turns: sage.context_trimmed, the oldest dropped
  frames         sage.frames.clear -> sage.frames.cleared with what was dropped
  idle (--idle)  silence streamed for idle_seconds: sage.idle_warning, then sage.session_ending idle;
                 sage.keepalive after the warning postpones it
"""
import argparse
import asyncio
import base64
import io
import json
import time

import numpy as np
import soundfile as sf
import websockets


def load(path: str) -> np.ndarray:
    a, r = sf.read(path, dtype="float32", always_2d=True)
    a = a.mean(axis=1)
    if r != 24000:
        a = np.interp(np.arange(0, len(a), r / 24000), np.arange(len(a)), a).astype(np.float32)
    return a


def jpeg(color) -> str:
    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (320, 240), color).save(buf, "JPEG")
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


class Call:
    def __init__(self, url, session=None):
        self.url, self.session, self.events = url, session or {}, []

    async def __aenter__(self):
        for attempt in range(30):            # one call at a time: the previous one may still be closing
            try:
                self.ws = await websockets.connect(self.url, max_size=2**23)
                break
            except websockets.exceptions.InvalidStatus as error:
                if error.response.status_code != 503 or attempt == 29:
                    raise
                await asyncio.sleep(1)
        self.reader = asyncio.create_task(self._read())
        await self.ws.send(json.dumps(dict(type="session.update", session=dict(type="realtime", **self.session))))
        return self

    async def __aexit__(self, *exc):
        self.reader.cancel()
        await self.ws.close()

    async def _read(self):
        try:
            async for raw in self.ws:
                m = json.loads(raw)
                m["_t"] = time.monotonic()
                self.events.append(m)
        except Exception:
            pass

    async def send(self, **m):
        await self.ws.send(json.dumps(m))

    async def stream(self, audio: np.ndarray, seconds: float | None = None):
        """Real-time PCM16 in 0.1 s chunks; pads with silence to `seconds`."""
        if seconds is not None and len(audio) < seconds * 24000:
            audio = np.concatenate([audio, np.zeros(int(seconds * 24000) - len(audio), np.float32)])
        start = time.monotonic()
        for k in range(0, len(audio), 2400):
            await asyncio.sleep(max(0.0, start + k / 24000 - time.monotonic()))
            pcm = (np.clip(audio[k:k + 2400], -1, 1) * 32767).astype("<i2").tobytes()
            await self.send(type="input_audio_buffer.append", audio=base64.b64encode(pcm).decode())

    def of(self, kind, since=0.0):
        return [e for e in self.events if e.get("type") == kind and e["_t"] >= since]

    def transcript(self, since=0.0):
        return "".join(e.get("delta", "") for e in self.of("response.output_audio_transcript.delta", since))


def report(name, ok, detail):
    print(f"{'ok  ' if ok else 'FAIL'} {name}: {detail}", flush=True)
    return ok


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("url")
    ap.add_argument("--question", required=True, help="a spoken question (wav)")
    ap.add_argument("--idle", action="store_true")
    args = ap.parse_args()
    q = load(args.question)
    ok = True

    # capabilities + never + grant
    async with Call(args.url, dict(sage=dict(speak="never"))) as c:
        await asyncio.sleep(1.0)
        created = c.of("session.created")[0].get("session", {}).get("sage", {})
        updated = (c.of("session.updated") or [{}])[-1].get("session", {}).get("sage", {})
        caps = set(created.get("capabilities", []))
        ok &= report("capabilities", caps >= {"speak_control", "context_seed", "frames_clear", "idle_warning"} and updated.get("speak") == "never",
                     f"created {sorted(caps)}, max {created.get('max_session_seconds')}, updated speak={updated.get('speak')}")
        await c.stream(q, seconds=len(q) / 24000 + 8)
        held = c.of("sage.reply_held")
        audio = c.of("response.output_audio.delta")
        calls = c.of("response.function_call_arguments.done")
        ok &= report("never", len(held) == 1 and bool(held[0].get("held_id")) and not audio and not calls, f"{len(held)} held {[h.get('held_id') for h in held]}, {len(audio)} audio chunks, {len(calls)} ask_agent")
        t = time.monotonic()
        await c.send(type="response.create", event_id="grant", sage=dict(held_id=held[0]["held_id"]) if held else {})
        await c.stream(np.zeros(0, np.float32), seconds=8)
        audio = c.of("response.output_audio.delta", t)
        ok &= report("grant", len(audio) > 0, f"{len(audio)} audio chunks after response.create: {c.transcript(t)!r}")

    # seed
    async with Call(args.url) as c:
        await asyncio.sleep(0.5)
        for role, text in (("user", "My name is Alex and my dog is called Biscuit."), ("assistant", "Nice to meet you, Alex. Biscuit is a lovely name.")):
            await c.send(type="conversation.item.create", item=dict(type="message", role=role, content=[dict(type="input_text" if role == "user" else "text", text=text)]))
        await c.stream(np.zeros(0, np.float32), seconds=2)
        t = time.monotonic()
        await c.send(type="conversation.item.create", item=dict(type="message", role="user", content=[dict(type="input_text", text="What is my dog called?")]))
        await c.stream(np.zeros(0, np.float32), seconds=10)
        said = c.transcript(t)
        ok &= report("seed", "biscuit" in said.lower(), f"answer {said!r}")

    # trimmed
    async with Call(args.url) as c:
        await asyncio.sleep(0.5)
        for k in range(60):
            await c.send(type="conversation.item.create", item=dict(type="message", role="user", content=[dict(type="input_text", text=f"Note {k}: " + "the quarterly figures were discussed at length again " * 6)]))
        await c.stream(np.zeros(0, np.float32), seconds=3)
        trimmed = c.of("sage.context_trimmed")
        ok &= report("trimmed", len(trimmed) == 1 and trimmed[0]["dropped_items"] > 0 and trimmed[0]["kept_tokens"] <= 2000, str(trimmed[0] if trimmed else None))

    # frames
    async with Call(args.url) as c:
        await asyncio.sleep(0.5)
        for k in range(6):
            await c.send(type="conversation.item.create", item=dict(type="message", role="user", content=[dict(type="input_image", image_url=jpeg((40 * k, 80, 160)))]))
            await c.stream(np.zeros(0, np.float32), seconds=1)
        await c.send(type="sage.frames.clear", event_id="clear")
        await c.stream(np.zeros(0, np.float32), seconds=2)
        cleared = c.of("sage.frames.cleared")
        ok &= report("frames", len(cleared) == 1 and cleared[0]["dropped"] >= 5, str(cleared[0] if cleared else None))

    if args.idle:
        async with Call(args.url) as c:
            await asyncio.sleep(0.5)
            idle = c.of("session.created")[0]["session"]["sage"]["idle_seconds"]
            t = time.monotonic()
            warned = None
            while time.monotonic() - t < idle + 40 and not c.of("sage.session_ending"):
                try:
                    await c.stream(np.zeros(0, np.float32), seconds=1)
                except websockets.exceptions.ConnectionClosed:
                    await asyncio.sleep(0.5)            # the service ended the session: its last events are in
                    break
                if c.of("sage.idle_warning") and warned is None:
                    warned = time.monotonic() - t
                    await c.send(type="sage.keepalive", event_id="keep")
            ending = c.of("sage.session_ending")
            ended = ending[0]["_t"] - t if ending else None
            # warned near idle - min(60, idle/2); the keepalive then pushes the end to ~warned + idle
            good = warned is not None and ending and ending[0].get("reason") == "idle" and ended > idle + 5
            ok &= report("idle", bool(good), f"idle_seconds {idle}: warned at {warned and round(warned)} s, ended at {ended and round(ended)} s ({ending[0].get('reason') if ending else None})")

    print("PASS" if ok else "FAIL")


if __name__ == "__main__":
    asyncio.run(main())
