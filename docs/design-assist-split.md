# Design: a small server, and the "assists" as an optional client library

Status: step 4 complete, 21 Dec 2026. This is the spec the server, the
`sage-assist` library, the demo and external clients build against.

## Why

The server grew a supervisor, speech-to-text, answer checks, wake names and
transcript filtering, one fix at a time. That makes it opinionated: an
integrator who already has speech-to-text, an LLM and an agent
gets ours anyway, and the same features end up implemented twice. The model
itself needs none of it: it hears raw audio.

## The layers

1. **`sage_realtime` (core)** — the model runtime: loading, the per-second loop
   (`Session`, `Dialogue`), batching, voices. Keeps only what must act inside
   the one-second loop: barge-in, echo guard, answer nudge, speak permission
   (hold / grant), cancel, putting a result to the model at the right moment.
   Each is a switch with a default. No network, no LLM, no speech-to-text.

2. **`sage_realtime.server` (transport)** — OpenAI-Realtime-compatible
   `/v1/realtime` and the demo's `/ws`; admission / memory guard; logging
   switch. The model's own hand-overs go to the client as `ask_agent` function
   calls (as now). Adds the control and telemetry events below. No supervisor,
   no speech-to-text, no LLM calls of its own.

3. **`sage_assist` (optional library, same repo, own install extra)** — the
   supervisor, answer checks, promise check, early hand-off, wake names and
   transcript filtering, built on three small interfaces:
   - `Transcriber`: audio of one utterance -> text (+ how sure). Ships with a
     local Whisper one and an "external" one (the integrator pushes text).
   - `Decider`: an LLM behind any OpenAI-compatible endpoint (local, a relay,
     a cloud API); per-call options such as `reasoning_effort`.
   - `SageLink`: the connection to a server — sends the control events,
     receives the events below.
   You use the parts you want; nobody has to install it.

4. **The demo** — the server plus a small reference client built on
   `sage_assist` (Whisper + any OpenAI-compatible LLM). The browser page talks
   to the server; the server can *host* an assist client for a caller that
   brings none (config `assist`, off by default), wired through the same
   `SageLink` interface in-process, so the demo exercises exactly the public
   protocol.

5. **An external client** — speaks the same protocol with its own components (its
   speech-to-text, a relay, its agent), importing `sage_assist` or
   not.

## Protocol (revision 2, after a Codex review)

The server keeps the *authority* to apply, defer or reject a decision at the
model-step boundary; the client makes the decisions. Every command carries an
`id` (idempotent within a session) and gets an outcome event; replies and
utterances have ids so a client can refer to what it saw.

Client -> server:

| event | effect |
|---|---|
| `sage.handover {id, query, utterance_id?, unless_replied?: true, ttl_ms?}` | the model makes the request itself (an `ask_agent` call) at the next step boundary where it is not mid-reply. With `unless_replied`, if the model has started or finished a reply since `utterance_id` began, the server does NOT hand over and reports `covered` with that reply (the client then decides: check it, or hand over again) |
| `sage.quiet {id, on}` | quiet mode (only listening). Defined: does not cut a reply in progress; blocks hand-overs and grants while on |
| `sage.inject {id, query, content, status?, utterance_id?, expires_ms?}` | goes through the same queue as an agent's answer; dropped (`expired`) if a newer utterance supersedes `utterance_id` or `expires_ms` passes before it is admitted |
| `response.create {sage: {held_id?}}` | one grant; with `held_id`, only for that held reply (a stale grant is rejected) |
| `session.update {sage: {speak, units}}`, `sage.frames.clear`, `sage.keepalive` | (as before) |

Server -> client:

| event | content |
|---|---|
| `sage.command {id, status, reason?, reply_id?, call_id?}` | outcome of each command: `queued`, `applied`, `covered` (handover: the model answered; carries its reply), `expired`, `rejected` |
| `sage.unit` (opt-in) | per second: `n`, `input_seq` (which input second), `source` (audio / filler / text), `utterance_id` (the listener's current or last utterance), `action`, `reply_id`, `text`, `end_of_turn`, `speech_done`, `queued_audio_ms`, `user_speaking`, `voice_ms` (gate plain_ms; 1000 when gating is off), `quiet`, `forced`, `admitted` (result/inject ids the model took this second) |
| `sage.reply.done {reply_id, utterance_id, text, reason}` | a reply is over: `completed` (speech finished), `interrupted` (listener talked over it), `cancelled` |
| `sage.utterance {utterance_id, started_seq, ended_seq?}` | the listener's speech, as the model's speech detector cut it (for the client's own transcription windows) |
| `input_audio_buffer.speech_started` / `speech_stopped`, `sage.reply_held {held_id, utterance_id}` (sent at once, no transcript wait), ... | (existing, plus ids) |

Wire contract: versioned JSON schemas and example traces in `docs/protocol/`,
so a client in any language can implement it without installing Sage.

## What moves where

| today (server) | after |
|---|---|
| `ears` (Whisper helper), `note_speech`, `plausible_transcript` | `sage_assist.transcribe` (+ utterance cutting on the speech events, voice filter on `voice_ms`) |
| `consult` + supervisor prompt, `check_promise`, `early_handoff`, HANDOFF/PROMISE patterns | `sage_assist.supervisor` |
| `check_answer` + check prompt, `Dialogue.is_answer` conversion | `sage_assist.supervisor` (it sees the reply text and decides: hand over, or check and `sage.inject` a correction) |
| `addressed()` + `speak: when_addressed` names | `sage_assist.wake` (decides on its transcripts; grants with `response.create`) |
| `Backend.ask` (answering hand-overs for the demo page) | `sage_assist.agent` (the reference client's answer to `ask_agent`) |
| camera frames buffered for hand-over requests | the client (it has the frames: it sends them) |
| server `backend` / `supervisor_backend` / `ears_uds` settings | removed. Configure the optional hosted client under `assist` |

## Migration (revised; each step keeps the demo and external clients working)

0. Capture behaviour: deterministic traces of /ws and /v1/realtime (fake clock,
   scripted model units, stub STT and agent) as regression anchors.
1. One session driver for both transports; command ids, ordered application at
   step boundaries, outcome events, reply/utterance ids, `sage.reply.done`,
   conditional hand-over, inject through the result queue. (A first cut of
   handover/quiet/inject/units without ids is already in; it is replaced.)
2. `sage_assist` (Transcriber with a push entry point for external STT,
   Decider, SageLink), run in shadow mode against recorded inputs.
3. **Done.** The demo hosts the reference assist over the public link.
4. **Done.** External clients no longer need the legacy paths. The
   server runs without importing `sage_assist` unless hosting is configured
   or the caller supplies a session profile.
   See [trace migration](../tests/TRACES.md#step-4) for regression coverage.

## Hosting the reference client (step 3)

The [quick start](../README.md#quick-start) shows the optional server
`assist` object. It supplies `llm` (base URL, model, optional API key and
extra request fields), `supervisor` request options, `whisper` (local model
directory and device), `names`, `check_thinking` and `early_handoff`.
With the default `null`, an omitted or explicit `server` request runs the
model alone and reports `assists: "none"`. The caller can still select
`client` before audio.

When configured, a caller that omits assists or requests `server` gets a
local client. An explicit `client` selection before audio leaves the caller
in charge. Hosted sessions echo `when_addressed` when requested and use
the session's names for wake grants. The local subscriber uses
the Realtime event encoder with its own sequence and units enabled. Its
commands and function outputs use the same handlers as socket input.
The browser gets the reference agent. Realtime callers still own their
agent and receive transcription events from the hosted client.

The transports tee original input to the client. Realtime appends are
24 kHz PCM16 before resampling, and browser seconds are 16 kHz float32
after clipping. The cutter uses the public sample ranges. Filler and
typed inputs consume no samples. Live text is paired with text utterances
in order. The page keeps its existing messages for transcripts, decisions,
checks, hand-overs and held replies.

Run `python tests/test_hosted.py` to compare both hosted routes with an
external assist over a localhost WebSocket using scripted CPU models.
