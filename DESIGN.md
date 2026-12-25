# Sage Realtime — design (as built, 20 Dec 2026)

A full-duplex voice (and camera) conversation service around the open
Sage-Interaction model (a MiniCPM-o 4.5 fine-tune, Apache-2.0). It listens and
speaks at the same time, one second at a time, and can hand questions to a
second, larger model (the "backend") over an OpenAI-compatible API.

Everything on the serving path is our own code (`sage_realtime/`), reading
weights from safetensors files: input gate, audio encoder, language model,
conversation loop, speech-token model, vision encoder, token-to-waveform
(flow + vocoder), server, page. No `trust_remote_code`, no pickles, no
original Python packages. For a comparison of the waveform stage with the
original implementation, see `tests/verify_sound.py`.

## 1. The loop

Every second the client sends one second of microphone audio (and optionally
one camera frame). For that second the service:

1. **gates** it (Silero speech detector): non-speech seconds become exact
   silence, as in the original demo;
2. **listens**: mel spectrogram → audio encoder → 10 embeddings;
3. **looks** (camera): the frame → 64 embeddings;
4. **thinks**: the language model reads the unit
   `<unit> {<image>…</image>} <|audio_start|> audio <|audio_end|>` and chooses
   *listen*, *speak* (≤ 19 words-pieces of text) or *delegate* (a JSON request);
5. **speaks**: speech tokens for the new text (25 per second of sound) →
   flow (mel) → vocoder → 24 kHz samples, streamed back.

Compute per second on an RTX 5090, full precision: ~0.05 s listening,
~0.3 s speaking, worst ~0.5 s. Replies start ~1 s after the listener stops.

## 2. Protocol (one WebSocket per conversation: `GET /ws`)

All messages are JSON text frames. After `hello`, an accepted connection
receives `ready` first, then `session.updated` with the effective settings.
`ready.backend` is `{"model":"<model name>"}` if the service has an assist
configured, otherwise `null`.

Only a hosted assist sends `heard`, `supervisor`, `answer` and answer-check
cards (`request` and `answer` with `check: true`). The model can still send
a regular `request` when `session.sage.assists` is `"none"`. In that mode,
answer the query yourself. Copy the request's `task_id` into `call_id`
and encode the reply or error as a JSON string in `output`.

```json
{"type":"conversation.item.create","item":{"type":"function_call_output","call_id":"task_123","output":"{\"reply\":\"Paris.\"}"}}
```

Client → service

| type | fields | meaning |
|---|---|---|
| `hello` | `camera` bool, `voice` name, `record` bool, `tail` "spread"/"oneshot", `assist` 0/3/5, `echo` bool, `barge` bool, `supervisor` bool, `page` {…} | first message; options for this conversation (all optional) |
| `audio` | `seq`, `data` (base64 float32 LE, 16 kHz mono, exactly 16000 samples), `queued` (seconds of reply audio not yet played), `frame` (base64 JPEG, optional) | one second of input, sent when it has been spoken |
| `text` | `text` | typed input in place of a second of audio |
| `client` | anything | page observations (playback gaps…), trace only |
| `stop` | | end the conversation |

Service → client

| type | fields | meaning |
|---|---|---|
| `ready` | `session`, `input_rate` 16000, `output_rate` 24000, `camera`, `runtime`, `backend`, `max_session_seconds` | accepted |
| `session.updated` | `session.sage` | effective settings |
| `busy` | | all conversation slots taken (connection closes) |
| `unit` | `n`, `action` listen/speak/delegate, `text`, `end_of_turn`, `user_speaking`, `scores`, `compute`, `context_tokens`, … | what the model did with that second |
| `audio` | `epoch`, `seconds`, `data` (base64 int16 LE, 24 kHz mono) | reply sound; play in order, drop pieces whose `epoch` is older than the last `interrupt` |
| `interrupt` | `epoch`, `reason` | the reply was cut: stop and discard queued audio |
| `request` | `task_id`, `query`, `by` model/supervisor | query for the hosted agent or client |
| `answer` | `task_id`, `status`, `content`, `seconds` | the backend's answer (the voice model speaks it when the listener is not talking) |
| `heard` | `n`, `to`, `text` | transcript of what the listener said (display only; the voice model never sees it) |
| `supervisor` | `decision`, `query`, `quiet` | the supervisor stepped in |
| `error`, `bye` | `message` / `reason` | end |

`GET /api/health` → readiness, conversations in use / allowed, runtime
details (GPU, memory, which parts are ours), configured assist model, limits.

A Python client is in `sage_realtime/client.py`; `examples/talk_to_file.py`
uses it.

## 3. The backend contract (what an agent implements)

The optional hosted `sage_assist` client uses an OpenAI-compatible
`/v1/chat/completions` endpoint in two roles.

* **answering** (`sage_assist/prompts/backend.txt`): user message
  `{"type":"delegate","task_id":…,"query":…,"form":"short"|"long"}`; reply
  `{"content": "..."}` — text that will be spoken: one sentence ≤ 180
  characters for "short"; the requested piece (poem, list…) ≤ 700 characters
  for "long". The voice model reads results out word for word (measured).
* **supervising** (`sage_assist/prompts/supervisor.txt`, optional): after each transcribed
  utterance (and when the voice model promises work it did not ask for), the
  conversation so far → `{"decision": leave|delegate|quiet|resume, "query", "form"}`.
  While an agent call is running and the integrator can act on it, also `steer|cancel`
  (`sage_assist/prompts/steer.txt`).

An external agent answers `ask_agent` on the [Realtime protocol](docs/protocol/README.md).
It can select client assists to supply its own transcription and decisions.

## 4. Assists (model controls and optional hosted client)

| assist | what | why |
|---|---|---|
| answer nudge | +3 on the "speak" score for 3 silent seconds after ≥ 0.3 s of speech with no reply | left alone the model often stays silent after clear questions (suite: 46 → 58 of 63 answered) |
| echo guard | quiet speech-like input while its own reply plays is treated as silence | without headphones it answered its own echo |
| voice interrupts | clear speech during a reply ends it; talking over the end of a reply cuts the rest | the model rarely yields by itself, even with headphones |
| supervisor | the backend model reads the transcript and can force a hand-over or quiet mode | the voice model rarely delegates (2 of 11 alone, 13 of 16 with it) |

Measured on the test suite (`suite/`, 13 recorded/scripted conversations,
replayed exactly). The supervisor requires a configured assist.

## 5. Memory and context

The language model's context is bounded: when it holds more than 8000 tokens,
the oldest whole seconds are forgotten down to 5000 (only between replies);
camera frames are kept for the newest 30 frames only (the sound of older
seconds stays). Training used up to 32,768 tokens; a context full of frames
made the model passive.

## 6. Several conversations

Weights are shared; each conversation has its own language-model cache,
listener state and sound stream. Every model call goes through one GPU worker,
one call at a time; with two conversations on a 5090 there is no queueing
(measured). `max_conversations` (default 2) caps it; memory per conversation
is ~1.3 GiB (language-model cache) + ~2 GiB (sound-stage caches, float32 as
the original). Beyond the cap a caller gets `busy`.

## 7. Traces and privacy

Logging is per conversation and OFF by default (`record_default`, page
setting "Keep a log"). When on: `sessions/<id>/{meta.json, events.jsonl,
input.wav (float), output.wav, frames/*.jpg}`, deleted after `ttl_days` (7).
When off, nothing is written. The hosted client can transcribe the listener
with faster-whisper in the Sage process, on CPU or on the Sage GPU.

## 8. Running it

`python -m sage_realtime.server --config service.json --uds web.sock` (or
`--port`). Config keys: `checkpoint`, `voice` (voice pack), `voices` {name:
pack}, `vad_model`, `bits` (16 or 8), `vision`, optional `assist` (see the [quick start](README.md#quick-start)), `max_conversations`,
`frame_memory`, `record_default`, `ttl_days`, `token`. Voice packs are made
once per voice with `tools/make_voice_pack.py` (uses the original speech
tokenizer + speaker model, offline).

Hardware: full precision needs ~20 GiB + per-conversation memory (5090: 2
conversations); 8-bit language model ~13 GiB at load (fits a 4090, one
conversation).
