#!/usr/bin/env python3
"""Live check of the client control events on /v1/realtime (design-assist-split.md):

  python tests/protocol_controls_live.py ws://127.0.0.1:18080/v1/realtime

  units      session.update {sage: {units: true}} -> one sage.unit per second
  inject     sage.inject {content} -> the model speaks it (transcript deltas follow)
  handover   sage.handover {query} -> an ask_agent function call with that request
  quiet      sage.quiet {on: true} -> later units report quiet; off again -> not quiet
"""
import asyncio
import base64
import json
import sys
import time

import numpy as np
import websockets


async def main():
    url = sys.argv[1]
    events = []
    async with websockets.connect(url, max_size=2**23) as ws:
        async def read():
            async for raw in ws:
                m = json.loads(raw)
                m["_t"] = time.monotonic()
                events.append(m)
                if m.get("type") == "response.function_call_arguments.done":           # answer the agent call
                    await ws.send(json.dumps(dict(type="conversation.item.create", item=dict(
                        type="function_call_output", call_id=m["call_id"], output=json.dumps({"reply": "It is sunny and 21 degrees."})))))

        reader = asyncio.create_task(read())
        await ws.send(json.dumps(dict(type="session.update", session=dict(type="realtime", sage=dict(units=True)))))
        silence = base64.b64encode(np.zeros(2400, "<i2").tobytes()).decode()

        async def stream(seconds):
            start = time.monotonic()
            for k in range(int(seconds * 10)):
                await asyncio.sleep(max(0.0, start + k / 10 - time.monotonic()))
                await ws.send(json.dumps(dict(type="input_audio_buffer.append", audio=silence)))

        def of(kind, since=0.0):
            return [e for e in events if e.get("type") == kind and e["_t"] >= since]

        ok = True

        def report(name, good, detail):
            nonlocal ok
            ok &= bool(good)
            print(f"{'ok  ' if good else 'FAIL'} {name}: {detail}", flush=True)

        await stream(3)
        report("units", len(of("sage.unit")) >= 2, f"{len(of('sage.unit'))} sage.unit in 3 s; last {({k: v for k, v in of('sage.unit')[-1].items() if k != '_t'} if of('sage.unit') else None)}")

        t = time.monotonic()
        await ws.send(json.dumps(dict(type="sage.inject", event_id="note", query="Meeting update", content="The meeting has moved to three o'clock.")))
        await stream(10)
        said = "".join(e.get("delta", "") for e in of("response.output_audio_transcript.delta", t))
        report("inject", "three" in said.lower() or "3" in said, f"model said {said!r}")

        t = time.monotonic()
        await ws.send(json.dumps(dict(type="sage.handover", event_id="weather", query="What is the weather in London right now?")))
        await stream(14)
        calls = [json.loads(e["arguments"]).get("request") for e in of("response.function_call_arguments.done", t)]
        said = "".join(e.get("delta", "") for e in of("response.output_audio_transcript.delta", t))
        report("handover", any("weather" in (c or "").lower() for c in calls), f"ask_agent {calls}; then said {said!r}")

        t = time.monotonic()
        await ws.send(json.dumps(dict(type="sage.quiet", event_id="quiet", on=True)))
        await stream(3)
        q_on = [u.get("quiet") for u in of("sage.unit", t)]
        t = time.monotonic()
        await ws.send(json.dumps(dict(type="sage.quiet", event_id="resume", on=False)))
        await stream(3)
        q_off = [u.get("quiet") for u in of("sage.unit", t)]
        report("quiet", q_on and q_on[-1] is True and q_off and q_off[-1] is False, f"quiet on -> {q_on}, off -> {q_off}")
        caps = (of("session.created") or [{}])[0].get("session", {}).get("sage", {}).get("capabilities", [])
        report("capabilities", {"handover", "quiet", "inject", "units"} <= set(caps), str(caps))
        reader.cancel()
    print("PASS" if ok else "FAIL")


if __name__ == "__main__":
    asyncio.run(main())
