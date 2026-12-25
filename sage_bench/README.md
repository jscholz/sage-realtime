# Simulated phone

Use the repo's Python environment with SciPy installed (`uv sync --extra bench`).
Run from the repo root. Each invocation opens one session. JSON goes to stdout
and a short table goes to stderr.

```sh
export SAGE_BENCH_TTS_VOICE=/path/to/voice.onnx
export SAGE_BENCH_TTS_COMMAND="uvx --offline --from piper-tts piper"
python -m sage_bench --scenario echo_only --url ws://127.0.0.1:18080/v1/realtime --echo raw
python -m sage_bench --scenario double_talk_barge --echo cancelled > result.json
python -m sage_bench --scenario meeting_handover --llm-url http://localhost:8000/v1 --model default
```

Sage needs sage.2 client assists. The default `cancelled` setting bypasses
server AEC even when the simulated mic contains echo. Use `raw` to exercise
server AEC on a server with echo cancellation available. The phone renders
100 ms at a time, adds near-end speech, room reflections and noise, then sends
the mic block. A clear drops queued audio. Reflections from already played
samples continue. Playback reports use cumulative played time per reply and
a jittered, nondecreasing microphone sample index.

Use `--scenario converging` to simulate a client canceller. Set
`acoustics.converge_s` (default 3) to the required cumulative playback time.
The synthetic room leaks at the configured gain until that point, then only
near-end speech and noise remain. Pauses do not count. Optional top-level
`"restart_at": 7.5` restarts the simulated canceller and sends `sage.input.reset`
at the first 100 ms block boundary at or after 7.5 seconds of scenario time.
The `double_talk_barge` scenario sets `input.echo_warmup_ms` to zero so its
early voice interruption still tests barge-in. Use `--scenario late_barge`
to test an interruption five seconds into playback with default warm-up.
Set `acoustics.mode` to `decorrelated` in a converging scenario to simulate
low-coherence leakage. The residual flips polarity randomly every 20 ms,
preserving its power until convergence.

## Capture and replay

Use a fresh private directory for each run. Captures include voices, transcripts
and other session data. Never commit them.

```sh
python -m sage_bench --url "$SAGE_URL" --scenario echo_only --echo raw --save-capture runs/case
python bench/replay_cut.py runs/case
```

Capture buffers the session in memory and writes mode 0600 files before checking
scenario expectations. The mono PCM16 WAVs start at client sample zero.
`mic-as-sent.wav` contains the bytes sent after mixing. `reference.wav` contains
speaker samples before room simulation, including silence during gaps.
`result.json` matches stdout.

* `events.jsonl` records wire events with Unix seconds in `received_at`, the number
  of microphone samples sent in `at_sample`, and decoded `audio_bytes` instead of
  audio payloads. Custom transports expose only their normalized events.
* `replies.jsonl` uses the same receipt clock. Each chunk has a string `reply_id`,
  `samples`, `played_samples`, and a playback offset in `start_sample` and
  `start_ms` (both null if never played).
* `playout.jsonl` preserves each playback report, including its jittered
  `at_sample`. The extra `sent_sample` locates it relative to microphone appends.

Replay requires the `aec` extra and runs the raw conditioner with default policy,
even for a `cancelled` run. It scores complete seconds overlapping speaker audio
or reported as playing by the server. A star marks a near-end decision.
`plain_ms` comes from the matching server unit and is null if unavailable.
Replay uses receipt as a proxy for server send time and only has the rendered
portion of interrupted replies. Network timing and server-side float samples
before PCM conversion can affect scores. It does not regenerate VAD or model
decisions. A near-end mark alone does not imply a cut.

The WAV pair works with the bench `SAGE_ECHO_CASE` impulse-response test.
`tests/test_echo_real.py` expects four specific replies, one start per reply,
numeric playout indices and recording-specific verdicts. Bench logs retain
individual chunks and wire IDs. `bench/linear_echo.py` can read both WAVs,
but its comparison also requires a separate `stt-input.wav` and word labels.

## Scenarios

Pass a [built-in](scenarios/) name or a JSON path to `--scenario`.
Copy a JSON file to customize it. All times are seconds except `jitter_ms`.
`--seconds` overrides the run length, including time for the last answer.

| Name | Exercise |
| --- | --- |
| converging | Leak the first three seconds of played audio through the simulated room, then remove the leak. |
| late_barge | Interrupt five seconds into playback, after the default warm-up and the canceller have settled. |
| echo_only | Inject a long answer three seconds in and listen for false cuts. |
| double_talk_barge | Start speaking two seconds into playout. |
| meeting_handover | Grant on wake, delegate, then speak three unrelated lines during the 24 s wait. The result should be spoken on arrival. |
| followup_attention | Address the assistant once and ask again inside the attention window. |
| call_always | Ask two questions with unrestricted speech. |
| call_handover | Ask something only the backend knows in a call. Its answer must be spoken once. |
| call_cut_handover | Interrupt the voice one second into its own reply to a request the supervisor delegates. The backend's answer must still be spoken. |
| call_delegate_after_reply | Ask about something only a camera would show. The transcript arrives 2.5 s late, so the voice normally finishes its own reply before the supervisor delegates. The backend's answer must still be spoken. |

- Each line has `text`. Supply a matching `wav` relative to the JSON file or
  synthesize the text locally before the session starts. The bench downmixes
  and resamples to 24 kHz and plays the full clip at its natural duration.
  `--tts-command` and `--tts-voice` override the environment variables above.
  The default command is `piper`. It receives text on stdin and arguments
  `-m VOICE -f OUTPUT.wav`. Set `voice` on a line to override the model.
  WAVs are cached under `~/.cache/sage_bench` by text, voice and command.
  For another provider pass `tts=` to `run` with a `synthesize(text, voice)`
  method returning mono float32 at 24 kHz. Scripted CPU tests use `TestTone`.
- Set one of `at`, `after_start` (from first played sample) or `after_reply`
  (from completion and queue drain). Relative triggers use the one-based
  `reply` number, default 1. An unmet trigger leaves the line unscheduled.
- `settings` includes `speak`, `names`, `attention_s`, `interrupt_response`
  and `input.echo`. The transport keeps one client Assist for every speak mode,
  including `always`. In `always` it observes playback and transcripts
  without calling the decider, even with `--llm-url`. Use `--active-assist`
  to enable supervision, promise handling and checks in this mode. A scenario can also set top-level `"active_assist": true`. Active supervision uses the library's defaults, so calls run without answer checks.
  Scripted checks return `CONFIRMED`. The transport emulates `when_addressed`
  using `never` plus the configured wake names. Native `when_addressed`
  requires hosted STT. At utterance start and end, the bench matches
  overlapping clips on the `client_samples` clock. A clip that starts in
  the first non-speaking unit and continues past it stays available for
  the next utterance. The bench schedules each match
  for the last matched clip’s end plus `transcript_delay` (default 0.25 s,
  override with `--stt-delay`). If that time has passed, it submits
  immediately. No STT is needed.
- Each line's scripted `decision` defaults to `leave`. Use `answer` for
  attention or `delegate` for handover. With `--llm-url`, Assist sends
  transcript context to that OpenAI-compatible base URL using `--model`
  and optional `--llm-key-env NAME`. The agent still uses `agent.answer` and
  `agent.delay` for each ask_agent call. Optional `agent.answers` is a list of
  `{"match", "answer"}`: the first entry whose `match` occurs in the request is
  used, so a scenario with several questions can script a fitting answer to each.
- `acoustics.mode` is `none`, `synthetic`, `converging`, `decorrelated` or `measured`. Set linear `gain`,
  additional device `delay`, and `jitter_ms` (uniform offsets up to ±100 ms
  in the examples). Noise is present in all modes.

## Private measured path

Use synchronized mic and played-reference WAVs. Select a stretch with
speaker audio and no near-end speech. Include enough variation to excite the
room. The estimator fits a regularized 600 ms impulse response at 24 kHz,
including any existing device lag. Keep recordings and IRs outside the repo.

```sh
python -m sage_bench --estimate ~/private/mic.wav ~/private/reference.wav ~/private/room.npy --start 5 --stop 20
python -m sage_bench --scenario echo_only --ir ~/private/room.npy
```

The estimator refuses existing outputs and repository destinations. `--ir`
sets measured mode with gain 1 and no extra delay. In JSON use
`"acoustics": {"mode":"measured","path":"/absolute/path/room.npy","gain":1,"delay":0}`.

## Another transport

Implement [Transport](transport.py) and run
`python -m sage_bench --transport bridge:Bridge --url ws://localhost:9000 --scenario call_always`.
Or await `sage_bench.runner.run(sage_bench.scenario.load("call_always"), Bridge(url))`.

The seven transport operations are sufficient for audio-only runs. An optional
`submit(uid, text)` method opts into scripted transcripts. Supply `client_samples`
on utterance edges and unit records so filler does not advance the audio clock.
Only transports without sample timing fall back to one second per unit.
The built-in transport accepts a decider at construction. The runner supplies
a scripted fallback through the optional `default_decider(decider)` method.

This example bridge uses binary mono PCM16LE at 24 kHz for input and JSON
with base64 audio for output. Translate the controls and event keys to suit
your protocol. For WebRTC, resample at this boundary.

```python
import base64, json, numpy as np, websockets

class Bridge:
    def __init__(self, url):
        self.url = url

    async def connect(self, settings):
        self.ws = await websockets.connect(self.url)
        await self.send_control(dict(type="configure", settings=settings))

    async def send_audio(self, pcm_int16, rate):
        await self.ws.send(pcm_int16.astype("<i2").tobytes())

    async def events(self):
        async for message in self.ws:
            event = json.loads(message)
            if event["type"] == "audio":
                event["pcm"] = np.frombuffer(base64.b64decode(event.pop("data")), "<i2")
            yield event

    async def send_playback(self, reply_id, played_ms, at_sample, queued_ms):
        await self.send_control(dict(type="played", reply_id=reply_id, played_ms=played_ms,
                                     at_sample=at_sample, queued_ms=queued_ms))

    async def answer_call(self, call_id, text):
        await self.send_control(dict(type="answer", call_id=call_id, text=text))

    async def send_control(self, event):
        await self.ws.send(json.dumps(event))

    async def close(self):
        await self.ws.close()
```

Yield ordered dictionaries with a `type` and the following fields.

| Type | Fields |
| --- | --- |
| audio | reply_id, pcm (mono int16 array) |
| transcript | reply_id, delta |
| done | reply_id, reason (completed/interrupted/cancelled), optional text, cause, evidence and source.call_id |
| result | reply_id, call_id for early result attribution |
| unit | client_samples (optional capture span) |
| utterance_start / utterance_end | utterance_id, started_seq, ended_seq on end, optional client_samples |
| call | call_id, query |
| held / dropped | held_id, reason on drop (granted or replaced) |
| cleared | optional reason, flush the speaker queue |

Echo scenarios use a `sage.inject` control with query and content. Bridges
must translate it to their own reply trigger. Bridges own their wake logic.

## Reading a run

A false interrupt is a clear with no scheduled speech in the preceding
second. Attempts count lines starting during playback. A clear during that
line or up to one second later counts as a catch. Compare played and generated
seconds separately from transcript completion, which checks completed status
and delta agreement with final text when supplied. A completed generation
can still lose queued audio.

Latencies are seconds. First audio is measured at receipt after each line
and before the next line. Decision latency runs from external transcript
submission to the supervisor decision. The JSON `decisions` list includes
each Assist decision, its reason and query, the utterance ID and text, and
seconds since submission (null if no transcript was submitted). This includes
grants and holds, which are excluded from `decision_latency`.
Handover latency links an agent
answer to its first played result sample by call ID. Missing audio gives JSON null.
Cut evidence is included when supplied by the server.

Add an `expect` object to check integer metrics with `_min` or `_max`.
The CLI prints every failed check and exits nonzero. All built-ins require
played audio (`replies_min`) and zero false interrupts. A transcript alone
fails with `no reply audio`. The attention scenario requires two grants.
The meeting requires one grant, exactly one call, three lines fully
inside the 24 s wait (`waiting_lines_min`) and result playout within
two seconds of answer arrival (`handover_spoken_within_s`).

Run `python tests/test_sage_bench.py` for the localhost CPU tests. The
optional private capture test estimates the echo path in memory.

## Speech fidelity

Run from the repo root with the server already running. Install the `bench`
and `assist-whisper` extras and configure the local Piper command and voice
as above. Supply an already downloaded faster-whisper model directory or
cached name via `--stt-model` or `SAGE_BENCH_STT_MODEL` (default `small.en`).
Scoring uses CPU int8 and never downloads a model.

```sh
python bench/speech_fidelity.py --label before --output runs/before.json \
  --url 'ws://127.0.0.1:18080/v1/realtime?record=1' \
  --health http://127.0.0.1:18080/api/health --repeats 3 --reference-tts
python bench/speech_fidelity.py --label after --output runs/after.json \
  --repeats 3 --reference-tts
python bench/speech_fidelity.py --compare runs/before.json runs/after.json
```

The default URL omits the recording query. Recording can leave a separate
copy on the server. The JSON contains **private audio**, transcripts, case
texts, the session ID when available and the optional initial health snapshot.
Keep it under ignored `runs/`. Never commit it, the Piper cache or private
cases. Use `--cases runs/cases.local.json` to replace the built-in
[public cases](../bench/speech_cases.json) with an array like this one.

```json
[
  {"id":"sample","kind":"result","text":"The tide is rising."},
  {"id":"journey","kind":"prompt","text":"Tell me a long story about a river.","min_seconds":90}
]
```

Select a kind or ID with `--only prompt` or `--only shore`. Each repeat
opens a fresh session with no echo. Results use `sage.inject` with a direct
verbatim reading request to avoid a handover preamble. The server caps
the result at 700 characters. The model can paraphrase. WER always compares
speech with the **server reply**, including for spoken Piper prompts.
`min_seconds` flags short replies and keeps them in the results. Sessions
stop after reply playback drains or at `--timeout` seconds (default the
larger of 120 and twice the requested minimum plus 30). Missing and
incomplete replies are reported. HTTP 503 triggers a delayed retry.
Restart the same command to skip saved ID/repeat pairs, including timeouts.
Increasing repeats or expanding the selection fills in missing pairs.
Use a new output for a different server configuration or changed cases.

Each reply's `pcm16le` is base64 mono 24 kHz signed little-endian PCM.
Chunk offsets index that array in samples. The bench playback clock supplies
zero-filled gaps. Even unplayed bytes are retained. `audio_after_text_ended`
counts audio deltas from units after the first end-of-turn unit, excluding
audio in that unit. This can include normal synthesis tails. Unit records
preserve optional speech diagnostics. Span positions use the first reported
speech position in the latest positioned chunk at or before the error.

Whisper processes independent windows (default `--window 15` seconds,
quiet cuts within one second) with VAD, word timestamps and no previous
text context. English normalization handles punctuation, hyphens, common
units, cardinal numbers, decimals and some year readings. A split in the
server text can join at zero cost only against a matching heard word.
Alternate readings of dates, abbreviations or names can still score as
errors. `--reference-tts` runs the same scorer on Piper reading each server
reply to estimate this error floor.

The table pools edit counts over normalized reference words. A dash means
no denominator. Seconds count received samples excluding inserted gaps.
Bucket rows give the starting second of each ten-second playback interval,
with one contribution per reply reaching it. Errors follow heard word
starts, with deleted words interpolated between anchors. Each contiguous
error span counts once in its starting bucket. A slip recovers within eight
words on either side and under ten seconds. Longer spans and unrecovered
tails count as derails, including a final isolated mismatch. Inspect the
stored spans, raw STT words and reference scores before attributing an
error to synthesis.

### Pacing and uplink experiments

To compare clean room tone with packet concealment, keep the seed, noise
level and cases fixed. Use separate output files for each condition.

```sh
python bench/speech_fidelity.py --only prompt --room-noise -48 --seed 7 \
  --uplink clean --output runs/clean.json
python bench/speech_fidelity.py --only prompt --room-noise -48 --seed 7 \
  --uplink conceal:0.1:20 --output runs/conceal.json
python bench/speech_fidelity.py --compare runs/clean.json runs/conceal.json
```

Only the microphone samples during reply playback are affected by default.
`--uplink-always` includes prompts and idle time. `--room-noise DB` mixes
white noise at the given RMS dBFS before impairment (off by default).
The random streams restart each session with `--seed` (default 0).

- `clean` is the default. It passes the microphone signal through.
- `loss:P:MS` independently replaces each MS-millisecond packet with silence
  with probability P between 0 and 1.
- `conceal:P:MS` repeats the previous output packet with a linear fade to
  half amplitude on each loss. The first missing packet uses silence.
- `jitter:MS` holds microphone blocks for up to MS milliseconds. Blocks
  arriving during the hold leave together in order. The runner drains
  pending audio before disconnecting. Speaker playback and acknowledgements
  stay on the device clock.

The JSON stores unit and reply character counts including whitespace,
produced audio seconds, text and speech token counts, and speech diagnostics.
Text tokens exclude the audio-start row of each nonempty condition. For
recorded sessions, `--trace-dir DIR` fills missing speech records from
`DIR/<session id>/events.jsonl` by reply ID and unit number. Missing counts
and incomplete totals remain null. Wire records take precedence.

Pace divides characters by received audio seconds. A unit crossing a bucket
or transcription boundary contributes in proportion to its audio samples.
The tables show mean, minimum and maximum chars/s across contributing
replies, the count of units with audio and no text (including tails), and
peak lag in characters. `stretches` merges overlapping five-second intervals
below 9 or above 16.5 chars/s, checked every second and at reply end.

At each transcription window end, `lag_curve` subtracts the original text
position of the last correctly aligned word from cumulative characters
received on the device clock. An unmatched window carries the previous
position forward. `max_lag_at` is relative to first playback. Estimated lag
seconds divide peak characters by overall reply pace. Word starts, queued
audio, punctuation and recognition errors can all affect this estimate.
A bucket with no window ending in it has no lag sample. Each error row
uses up to ten preceding seconds of pace and peak lag, also sampling lag
just before the error. Reference TTS has no unit timing.

The window summaries pool errors and reference words by pace and by lag
(under 15, 15 to under 30, and at least 30 characters). Counts are windows.
These associations alone cannot establish what caused a slip or derail.
