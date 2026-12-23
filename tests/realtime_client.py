"""Drive /v1/realtime like a client bridge: session.update with the
ask_agent tool, 20 ms PCM16 chunks at 24 kHz in real time, function results
answered with a canned reply. Prints the conversation and an event count.

  realtime_client.py ws://127.0.0.1:18080/v1/realtime question1.wav [question2.wav ...] [--image x.jpg] [--out reply.wav]
"""
import argparse
import asyncio
import base64
import collections
import json
import time

import numpy as np
import soundfile as sf
import websockets


def load(path: str, gap: float) -> np.ndarray:
    a, r = sf.read(path, dtype="float32", always_2d=True)
    a = a.mean(axis=1)
    if r != 24000:
        a = np.interp(np.arange(0, len(a), r / 24000), np.arange(len(a)), a).astype(np.float32)
    return np.concatenate([a, np.zeros(int(gap * 24000), dtype=np.float32)])


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("url")
    ap.add_argument("wavs", nargs="+")
    ap.add_argument("--gap", type=float, default=8.0)
    ap.add_argument("--image")
    ap.add_argument("--out")
    args = ap.parse_args()
    audio = np.concatenate([np.zeros(24000, dtype=np.float32)] + [load(w, args.gap) for w in args.wavs])
    counts, said, heard, played = collections.Counter(), [], [], []
    t0 = time.monotonic()
    async with websockets.connect(args.url, max_size=2**23) as ws:
        await ws.send(json.dumps(dict(type="session.update", session=dict(
            type="realtime", instructions="(ignored)", output_modalities=["audio"],
            audio=dict(input=dict(format=dict(type="audio/pcm", rate=24000), turn_detection=dict(type="server_vad", create_response=True, interrupt_response=True)),
                       output=dict(format=dict(type="audio/pcm", rate=24000))),
            tools=[dict(type="function", name="ask_agent", description="ask the agent", parameters=dict(type="object", properties=dict(request=dict(type="string")), required=["request"]))],
            tool_choice="auto"))))

        async def reader():
            async for raw in ws:
                m = json.loads(raw)
                k = m["type"]
                counts[k] += 1
                at = time.monotonic() - t0
                if k == "response.output_audio.delta":
                    played.append(np.frombuffer(base64.b64decode(m["delta"]), dtype="<i2"))
                elif k == "response.output_audio_transcript.done":
                    said.append((at, m["transcript"]))
                    print(f"[{at:6.1f}] MODEL {m['transcript']}")
                elif k == "conversation.item.input_audio_transcription.completed":
                    heard.append(m["transcript"])
                    print(f"[{at:6.1f}] YOU   {m['transcript']}")
                elif k == "response.function_call_arguments.done":
                    request = json.loads(m["arguments"])["request"]
                    print(f"[{at:6.1f}] ask_agent({request!r})")

                    async def answer(call_id=m["call_id"], request=request):
                        await asyncio.sleep(1.5)
                        await ws.send(json.dumps(dict(type="conversation.item.create", item=dict(type="function_call_output", call_id=call_id,
                                                      output=json.dumps(dict(reply=f"The agent says: the answer to '{request[:40]}' is 42."))))))
                        await ws.send(json.dumps(dict(type="response.create", event_id="grant_" + call_id)))
                    asyncio.create_task(answer())
                elif k in ("input_audio_buffer.speech_started", "response.done", "error", "session.updated", "session.created"):
                    detail = m.get("response", {}).get("status") if k == "response.done" else m.get("error", {}).get("message") if k == "error" else ""
                    print(f"[{at:6.1f}] {k} {detail or ''}")

        task = asyncio.create_task(reader())
        chunk = 480
        start = time.monotonic()
        image = open(args.image, "rb").read() if args.image else None
        for i in range(0, len(audio), chunk):
            await asyncio.sleep(max(0.0, start + i / 24000 - time.monotonic()))
            pcm = (np.clip(audio[i : i + chunk], -1, 1) * 32767).astype("<i2").tobytes()
            await ws.send(json.dumps(dict(type="input_audio_buffer.append", audio=base64.b64encode(pcm).decode())))
            if image and i % 24000 == 0:
                await ws.send(json.dumps(dict(type="conversation.item.create", item=dict(type="message", role="user",
                                              content=[dict(type="input_image", image_url="data:image/jpeg;base64," + base64.b64encode(image).decode())]))))
        await asyncio.sleep(2)
        task.cancel()
    print("events:", dict(counts))
    if args.out and played:
        sf.write(args.out, np.concatenate(played).astype(np.float32) / 32768, 24000)


if __name__ == "__main__":
    asyncio.run(main())
