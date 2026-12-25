# Conversation traces

Run `python tests/test_traces.py` from the repo root with the project's Python
environment. A normal run only reads the goldens. It prints a unified diff
for each mismatch and exits nonzero on failure.

Each scenario runs twice through the WebSocket route handlers, including the
opening handshake. Each line in `traces/<scenario>.<transport>.jsonl` is one
JSON message sent to the client, in order. Keys are sorted. IDs are generated
from a fresh counter per run so references still have to match. We omit
`unit` latency, wait and compute measurements. Stub calls take zero seconds.
Audio duration, PCM payloads and speech boundaries remain in the comparison.

`trace_harness.py` runs the model inline and advances asyncio's clock to the
next timer whenever all tasks are waiting. This lets the real promise,
held-reply and filler timers run without sleeping. All I/O is in memory.
The model and speech detector are scripted, so these tests cover the server
and Dialogue's reactions to their outputs. They don't test inference quality.

All existing traces include the effective `echo_warmup_ms` in input receipts.
Realtime also advertises the capability and default in `session.created`.
Existing scenario fixtures set the process default to zero to preserve every
event outside the handshake, including early voice interruptions.
Run `python tests/test_echo_warmup.py` for the startup and restart cases.

## Add a scenario

1. Add a named `Scenario` in `scenarios()` in `test_traces.py`. Each `Second`
   sends one second of audio. Use `VOICE` followed by `LISTEN` for an utterance,
   or set `user_speaking` and `plain_ms` yourself. Supply one transcript per
   completed utterance, including noise.
2. Supply supervisor decisions in call order. Use `None` to leave the model
   alone or a query string to delegate. A promise can cause another call.
   Use `say(text)` for an attempted reply. Hold and forced delegation take
   precedence. For a spontaneous hand-over use `Second("delegate", query=...)`.
3. Put backend replies and check verdicts in `answers`. Realtime returns them
   as function outputs using the actual call ID. Use `RESULT` on the second
   the model should receive an answer or correction. The model speaks the
   supplied content. A confirmed check should have no result.
4. Set `controls` on the second they precede. Use the short /ws names.
   The socket maps these to Realtime events, including `grant` to
   `response.create`. Only Realtime needs a `units` switch. The default
   `delay` is one virtual second. Allow time for pending calls before ending
   the script and avoid exact timer ties. Gaps above 1.3 seconds can trigger
   Realtime filler input.

## Replace goldens deliberately

Run the comparison first and inspect the diff. For an intentional change run

```sh
python tests/test_traces.py --record
python tests/test_traces.py
```

This rewrites both files for every scenario. Review the changed and new JSONL
files, including event order, call IDs and reply completion on each transport.
Remove obsolete files separately if renaming a case.

## sage.2

The original scenarios use server assists. The scenarios in `client_cases()`
negotiate client assists and unit telemetry. Controls can supply `event_id`
explicitly for retries and cancellation. The harness assigns a deterministic
id when omitted. Use `held_id="first"` to reference the first actual hold,
`defer=True` to exercise the engine's deferred admission policy, and
`answer_delay` to let a control arrive before the agent's result.

Realtime supplies filler when input pauses. The long held and grant timeout
cases use /ws so the clock can advance without extra model steps. The
alignment case uses Realtime to check filler and sample counts.

Recording writes the schemas from `sage_protocol/schema.py` and copies
client-assist Realtime goldens to `docs/protocol/traces/`. The additional
`hosted_events.realtime.jsonl` example exercises the hosted adapter directly
for context trimming, transcription, idle warning and session ending.

Normal replay checks published copies, schema drift, all Realtime outputs
and event order. Run `python tests/test_protocol.py` for serialized Assist
and Bench requests and negative cases. Schema checks use the test-only
`jsonschema>=4.4` package in the test interpreter or in `python3` on PATH.

## Step 4

All eleven original scenarios now run the hosted assist on both transports.
None were removed. The scripted transcriber and decider replace the old
HTTP stubs, so the recordings exercise the real local link and event order.

- `direct`, `held`, `interrupt` and `controls` verify ordinary replies,
  manual grants, interruptions and explicit commands with the host attached.
- `delegate` and `model_delegate` distinguish a supervisor hand-over from a
  native call. A native call already seen by the assist skips consultation.
- `confirmed` and `correction` check a covered reply locally. A correction
  can be injected on the next second. Neither check calls the Realtime agent.
- `promise` retries against the completed reply ID after the promise timer.
- `addressed` echoes the requested mode and grants a specific held reply.
- `noise` leaves filtering to the hosted transcriber and assist.

Client-owned /ws recordings now return scripted function outputs for
`request` events, using the task ID as the call ID. The server no longer
supplies an agent in that mode. The `before_audio` recording switches to
an unconfigured server and verifies the effective `none` setting.

## Speakerphone checks

Install the server's `aec` extra and scipy. The protocol test uses the
Silero ONNX model in `weights/vad/` or the `silero_vad` Python package.
Run `python tests/test_echo.py` for ERLE, near-end waveform correlation
(allowing up to 20 ms processing delay) and thread CPU milliseconds per
audio second. Run `python tests/test_echo_protocol.py` for both websocket
paths and `python tests/test_self_speech.py` for transcript filtering.
The golden traces assume the optional backend is available.

Run the [audio bench](../sage_bench/README.md) against a running GPU server
with `python -m sage_bench --scenario echo_only --echo raw`. Repeat with
`--scenario double_talk_barge` and with `--echo cancelled` as a control.
The new bench uses client assists and scripted text, so it does not measure
hosted STT leakage. Run `python tests/test_sage_bench.py` for the CPU replay.

## Meeting regressions

`test_meeting` uses the same replay harness with explicit assertions for both
assist modes. The backend waits 24 virtual seconds while three more utterances
produce model holds. The test checks audio and original call identity for a
granted turn and independent offer lifetime for an ungranted turn.

The evidence update adds `evidence` to existing unit events and interrupted
replies in both transports. The scripted detector supplies only `plain_ms`,
so the probability fields are zero. The echo protocol tests exercise the
real detector and cancellation. No existing event order or audio changed.
