# Sage Realtime protocol — `sage.2` (client-owned assists)

The OpenAI Realtime protocol on `/v1/realtime`, plus `sage.*` events. This
file is the contract; JSON schemas (`*.schema.json`) and example traces
(`traces/*.jsonl`) next to it are generated from the server's tests and are
authoritative where they are more precise. The server advertises `sage.2` in `session.created`. The
[client schema](client.schema.json) covers commands and settings. The
[server schema](server.schema.json) covers events emitted by the Realtime
adapter, including the extensions to standard events. Run
`python tests/test_traces.py --record` to regenerate both schemas and the
[example traces](traces/) when updating the protocol. The
[hosted adapter example](traces/hosted_events.realtime.jsonl) supplements the
client-owned sessions with context trimming, hosted transcription and idle shutdown.

## Integrating a client: audio

The query switch `echo=0` disables the connection's [echo guard](../configuration.md#echo-guard-and-capture-mode),
which suppresses quiet speech below .015 RMS by default during playback
without confirmed near-end speech. Capture mode `sage.input.echo` is independent.

Send mono PCM16 at 24 kHz on `/v1/realtime`. The model needs echo-free
input. Choose one place to cancel speaker echo.

- **Browser or OS echo cancellation** uses the default `"cancelled"`.
  Keep this setting if your input is already free of speaker audio.
- **Phone speaker with a raw mic** needs `"raw"`. Playback reports are recommended.
  Install the server with `pip install '.[aec]'`. Check for `echo_cancel`
  in `session.created.session.sage.capabilities`, advertised only when
  the WebRTC AEC3 backend imports. Send this before the first audio append.

```json
{"type":"session.update","session":{"sage":{"input":{"echo":"raw"}}}}
```

Check `session.updated.session.sage.input.echo` before streaming. An invalid
value, raw without the backend, or setting echo after audio starts (even a
partial append) returns `unsupported_sage_setting` and keeps all prior settings.
Cancellation runs before model resampling, speech detection, interruption
decisions and hosted transcription. During raw playback the double-talk test replaces the fixed
voice interruption RMS threshold. The plain speech probability and duration
checks still apply.

### Client canceller warm-up

**By default, you cannot interrupt by voice during the first three seconds
of reply playback, counted in whole seconds across replies.** Some devices
play the reply straight back into the microphone while their echo canceller
adapts. The server silences protected microphone units before speech detection
and model input. This blocks both barge-in and tail cuts, including those
from real speech. Explicit commands such as `response.cancel`, `sage.cancel`
and `sage.mute` still work.

Check for `echo_warmup` in capabilities. `session.created` reports the default
and `session.updated` reports the effective `session.sage.input.echo_warmup_ms`.
To override the process default of 3000, send an integer from 0 through 60000
before the first audio append. Zero disables warm-up. Raw sessions validate
the value, ignore it and report zero.

```json
{"type":"session.update","session":{"sage":{"input":{"echo":"cancelled","echo_warmup_ms":4000}}}}
```

The server trusts the client’s cancellation setting. It runs no server canceller
or double-talk detector for cancelled input.

Each one-second input unit uses the same `playing` decision as interruption
detection. The server uses playback reports when available and otherwise
uses its playback estimate plus `playback_grace_s`. Each playing unit adds
1000 ms to the counter after the unit is evaluated. For example, a setting
of 1500 protects two playing units.

While the counter is below the setting, the server silences a unit if it
or the previous unit was playing. This one-unit hangover covers the reply
tail. **During warm-up, up to one extra second after a reply ends is not
heard.** Continuing speech passes through after that. The hangover and
gaps between replies do not advance the counter.

Protected `sage.unit` evidence includes
`warmup:true`, `warmup_played_ms` at the start of the second, `near_end:false`
and `echo_guard:true`.
The first audio unit after the counter reaches the setting carries
`warmup:false` and the elapsed count once, if units are enabled.
No separate completion event is sent.

After a route change or audio unit restart, send a new command ID before
the next audio append. Keep the capture sample clock and reply playhead
continuous. The optional `reason` is a string.

```json
{"type":"sage.input.reset","event_id":"route-2","reason":"route change"}
```

This restarts the counter at zero, including mid-reply. It leaves playback
and pending commands intact. Raw sessions accept it without changing state.

### Returning the cleaned microphone

For streaming transcription on the client, check for the `cleaned_audio`
capability alongside `echo_cancel`. Opt in on Realtime before the first
nonempty append.

```json
{"type":"session.update","session":{"sage":{"input":{"echo":"raw","cleaned_audio":true}}}}
```

Check that `session.updated.session.sage.input.cleaned_audio` echoes the
requested value. The stream defaults to off (`false`). It requires raw input.
Unknown modes or changes after capture starts return `unsupported_sage_setting`.

* `true` selects `"linear"`, recommended for transcription based on the
  [word-level replay](../../bench/linear_echo.md). It subtracts the echo
  predicted from the render reference without a nonlinear suppressor.
  Each nonempty append emits its own `input_audio_buffer.cleaned` range,
  including any partial frame. Echo can remain while the filter learns
  the path and during double-talk.
* `"aec3"` returns WebRTC cancellation with its nonlinear suppressor. It
  processes complete 10 ms frames and compensates for 224 samples of native
  buffering at 24 kHz. Up to 463 samples can be pending. Keep the connection
  open through orderly session end to receive the final range.

The model, detector and hosted transcription still use AEC3 in both modes.

Use the half-open `client_samples` ranges to assemble the stream. The
`audio` field contains base64 little-endian mono PCM16 at the declared
input rate (24 kHz on Realtime, 240 samples per frame). Cancellation runs
at that rate. The stream precedes model resampling, gating, residual
zeroing and one-second unit assembly.

```json
{"type":"input_audio_buffer.cleaned","seq":4,"client_samples":[0,240],"gap":true}
{"type":"input_audio_buffer.cleaned","seq":5,"client_samples":[240,242],"audio":"AQACAA==","aec":false}
```

Every appended sample is accounted for once, in order, across replies,
`sage.mute`, `sage.quiet` and `sage.frames.clear`. If samples must be skipped,
`gap: true` marks their exact range without audio or synthetic silence.
If cancellation fails, the server sends the original mic PCM with
`aec: false`. See the [normal append trace](traces/cleaned_audio.realtime.jsonl).
A reconnect starts a new session with both capture and cleaned sample
clocks at zero.

### Playback reports

With capability `playback_ack`, send `sage.playback` a few times a second during
playback and once more at the end or on flush. It works in both modes.

```json
{"type":"sage.playback","reply_id":"item_3","played_ms":750,"at_sample":96000,"queued_ms":250}
```

At input sample 96000 the speaker had played 750 ms of this reply. Use
the audio delta's `item_id` as `reply_id`. Count `at_sample` from zero at the
first append, at the client's input rate, on the same clock as `client_samples`.
Use the actual speaker position. Optional `queued_ms` counts audio still
buffered for this reply (zero on flush). Playback reports help place the reference for
subsequent replies. AEC3 estimates the remaining device delay. The server advances reported playback
and drains the queue on the microphone clock for the guard and tail interruption.
Without reports, or after 1.5 seconds without an update, it estimates playback
from send time and a 200 ms lead. The server ignores timestamps
over one second ahead, out-of-order timestamps and decreases in played time
while a report is fresh. It accepts one final report for the last flushed reply. This is a report, so no event ID or command outcome is
needed. The demo `/ws` takes the same `sage.input` in `hello`, uses 16 kHz
input samples and supplies `reply_id` on its audio messages.

## 1. Versions and capabilities

`session.created` carries `session.sage`:

```json
{"protocol": "sage.2", "capabilities": ["playback_ack", "speak_control", "context_seed", "frames_clear", "idle_warning",
  "commands", "handover", "quiet", "mute", "inject", "units", "replies", "utterances"],
 "assists": ["server", "client"], "max_session_seconds": 14400, "idle_seconds": 300}
```

- `protocol` names this document's version. A client that needs `sage.2`
  checks it and falls back (or refuses) otherwise.
- `session.created.session.sage.assists` lists the two accepted requests.
  Set `session.sage.assists` in `session.update` before the first audio.
  Read the effective value in `session.updated.session.sage.assists`.
  - `"client"` leaves all assists to the caller. Use `speak: "never"` and
    grants for client-side wake names.
  - `"server"` (the default) selects the hosted reference client when the
    service has an `assist` configuration. The server advertises
    `assist_hosted` and replies with `assists: "server", hosted_assist: true`.
  - `"none"` is a response only. With no `assist` configuration, an omitted
    or explicit `"server"` selection runs the model without transcription,
    supervision, answer checks or wake matching. A request for
    `speak: "when_addressed"` then falls back to `"never"` with manual grants.
- Hosted wake matching is opt-in. For example, send
  `{"type":"session.update","session":{"sage":{"speak":"when_addressed","names":["Robin"]},"audio":{"input":{"transcription":{"model":"whisper-1"}}}}}`.
  Session names replace configured defaults for this session only. The
  host uses its configured transcriber and ignores the requested transcription
  model. It echoes `speak: "when_addressed"` and grants individual held replies.
- The Realtime caller answers `ask_agent` calls in every mode. Command
  outcomes and command IDs are private to the issuing subscriber.

### Follow-ups and interruptions

Both settings can change mid-session via `session.update`.

```json
{"type":"session.update","session":{"sage":{"attention_s":20},"audio":{"input":{"turn_detection":{"interrupt_response":false}}}}}
```

- `session.sage.attention_s` overrides `session.sage.profile.attention_s`.
  Both are nonnegative seconds (default 20, 0 disables follow-ups).
  With hosted `when_addressed` or client Assist wake names under `never`,
  a granted turn opens a window measured from the reply’s `last_seq`, or
  the granted utterance’s `ended_seq` if no reply follows. Assist compares
  the next `started_seq` to this boundary. For interrupted replies, the next
  utterance may start up to two seconds before `last_seq`.
  A supervisor decision of `answer`
  or `delegate` grants the held reply and permits any hand-over. If supervision is
  disabled or no decider is configured, any follow-up gets a grant. Each such exchange renews the window.
  A `leave` stays held without renewing it. Mute, quiet and whole-utterance
  dismissals (“thanks, that’s all”, “that’s it”, “never mind”, “stop”,
  “okay thanks”) close it. Leading fillers and punctuation are ignored.
  A late dismissal still closes the window unless a later utterance received
  a grant. Assist logs these grants with reason `attention`.
- `session.audio.input.turn_detection.interrupt_response` defaults to true.
  Legacy `session.turn_detection.interrupt_response` also works. False disables
  voice barge-in, the model giving way and interruption of queued speech
  by the listener. Explicit cancellation, mute and switching `speak` to
  `never` or `when_addressed` still stop an active reply. Switching to `always`
  releases the current utterance’s waiting hand-over and drops older ones.
  `session.updated`
  echoes the effective boolean in the nested audio field and in
  `session.sage.interrupt_response`. The demo `/ws` retains its `barge` option.

### Session profile

```json
{"type":"session.update","session":{"sage":{"profile":{
  "agent":{"name":"Robin","aliases":["Rae"]},
  "user":{"name":"Alex","role":"editor"},
  "abilities":"read the user’s calendar",
  "about":"The team works in London.",
  "context":"meeting",
  "notes":"Guests include the design team.",
  "tell_model":"none"
}}}}
```

Only the nonempty string `agent.name` is required. A missing or blank
`user.name` resolves to "the owner". The supervisor and checker receive
`context` (`"call"` by default or `"meeting"`) and optional free-text `notes`.
The host uses the name
and aliases unless the caller has set `names` explicitly. A profile replaces
the previous profile for this session, including after audio starts.
`session.updated.session.sage.profile_set` is then true. The response omits
the profile itself. For mid-session profile updates, the server echoes the
request's `event_id` in `session.updated` or in the realtime error detail.
The hosted assist uses it for subsequent prompts.
Names, aliases and roles allow 64 characters each, with up to eight aliases.
Each of `abilities`, `about` and `notes` allows 1,000 characters. An invalid
profile returns `unsupported_sage_setting` and leaves settings unchanged.
`tell_model` defaults to `"none"`. At first audio, if the latest accepted profile
uses `"seed"`, the server reads a short description into context once while
held to listening. Later profile updates never re-seed the voice model.
Client-owned assists take the same object
as a [Profile](../../sage_assist/README.md#profiles-and-hooks).

## 2. Commands, ids and outcomes

Use a top-level `event_id` for `sage.handover`, `sage.quiet`, `sage.mute`,
`sage.cancel`, `sage.inject` and, with client assists, `response.create`.
Other events can omit it. Repeating a command id returns its latest outcome.
The server remembers 500 outcomes and keeps queued commands in that set until
they finish. Commands with ids receive one or more `sage.command` events.

```json
{"type": "sage.command", "id": "<event_id>", "status": "queued|applied|covered|admitted|expired|rejected|cancelled",
 "reason": "...", "seq": 812, "input_seq": 64, "reply_id": "...", "call_id": "...", "utterance_id": "..."}
```

| command | outcomes |
|---|---|
| `sage.handover {query, utterance_id?, unless_replied?, ttl_ms?}` | `queued` -> `applied` (+ `call_id` of the `ask_agent` it became; in `always` calls a plain hand-over is applied in the next second even while the model is speaking, one with `unless_replied` or `unless_replied_after` waits for the reply to end) / `covered` (+ `reply_id`, reason `model_replied` or `model_delegated` with the model's own `call_id`) / `expired` (ttl, default 12000) / `cancelled` |
| `sage.quiet {on}` | `applied` |
| `sage.inject {query, content, status?, utterance_id?, expires_ms?, call_id?, correction_of?}` | `queued` -> `admitted` (the model took it; it usually speaks it next) / `expired` (reason `superseded`: a newer utterance than `utterance_id` began; or `timeout`) / `cancelled` |
| `response.create {sage: {held_id?}}` (a grant) | `applied` / `rejected` reason `stale_held` (that offer expired, was dropped or was already granted) / `rejected` reason `not_needed` (speak is `always` or no offer matches) |
| `sage.input.reset {reason?}` | `applied` resets client canceller warm-up. Raw sessions acknowledge without changes. |
| `sage.cancel {target}` | stops an active reply by `reply_id`, revokes a queued command by id (target gets `cancelled`) or abandons an outstanding call by call id or hand-over id. Returns `applied` or `rejected` with reason `not_queued` |

Abandoning a dispatched hand-over by either ID sends its owner a
`cancelled` outcome with the original hand-over ID and `call_id`.
Pending calls time out after 120 seconds and return an error result.
An inject can answer a pending call by `call_id`. Without it, the server
matches a unique pending query, restricted to `utterance_id` if supplied.
Late function outputs for resolved calls are ignored.

A grant names the held reply it is for (`held_id` from
`sage.reply_held`). Without `held_id`, the server looks for a live model offer,
then a live result for the current turn. It skips stale offers. If none
remain, it rejects the grant with `stale_held` if a matching offer just
expired, or `not_needed` if none matched.
Use the result’s own `held_id` to grant a result from an earlier turn.

## 3. Ids and ordering

- **`seq`**: every server event carries `seq`, strictly increasing per session,
  in the order the server applied things. Process events in `seq` order.
- **`input_seq`**: the server cuts the input into one-second units and numbers
  them from 1 (audio resampled to 16 kHz; a second of silence it feeds when the
  client stops streaming has `source: "filler"`, a typed message
  `source: "text"`). Utterance boundaries, units and command application are
  all expressed in `input_seq`. Model priming is internal. It emits no events
  and consumes no input seconds. Speech starting at sample 0 of the first
  input has `input_seq: 1`, `started_seq: 1` and `audio_start_ms: 0`.
- **`utterance_id`**: assigned when the model's speech detector starts a new
  stretch of the listener's speech (`sage.utterance {utterance_id,
  started_seq}`; `ended_seq` follows). The same id appears on
  `input_audio_buffer.speech_started/stopped` as `item_id`. A typed input gets its own utterance with
  `source: "text"` and the same start and end sequence. It emits no audio VAD events.
- **`reply_id`**: one per model reply; equals the Realtime `item_id` of the
  assistant message (so `response.output_audio_transcript.delta.item_id` is
  the `reply_id`). `sage.reply.done {reply_id, utterance_id, text, reason:
  completed|interrupted|cancelled, last_seq, cause?, evidence?}` ends it, after its last audio.
  Completed replies omit `cause`. Interrupted replies report `barge_in`,
  `model_gave_way` or `talked_over_tail` and include the `evidence` from the
  input second at `last_seq` (§7), even when units are off. Cancelled replies report
  `response_cancel`, `mute`, `sage_cancel`, `speak_withdrawn` (permission
  changed) or `session_closed` (session ended during a reply).
- **Function calls**: every `ask_agent` call item carries
  `sage: {origin: "model"|"handover", utterance_id, reply_id?, command_id?}`.
- **Results**: a `function_call_output` or `sage.inject` the model takes shows
  in `sage.unit.admitted` (ids) at the second it happened; injects also get
  `sage.command admitted`.

**Native call vs a queued hand-over**: a hand-over is `covered` only by
activity tied to **its own** `utterance_id`: a model delegation or an earlier hand-over for that
utterance (reason `model_delegated`, with the model's `call_id`), or — with
`unless_replied` — a reply to that utterance. Hand-overs for other utterances
are never swallowed. Without `utterance_id` a hand-over is never covered.

## 4. Conditional hand-over, promises, quiet, reconnects

- **During a reply**: in `always` calls a plain hand-over (no `unless_replied`,
  no `unless_replied_after`) queued while the model is speaking is `applied`
  in the next second, one per second: the `ask_agent` call goes out while the
  reply continues, its `sage` carries no `reply_id`, and its result waits for
  the end of the reply, then is admitted and spoken like any other. A
  conditional hand-over waits for the reply to end, as does every hand-over
  with `never` or `when_addressed`, while quiet or muted, or when the server
  sets `handover_during_reply` to false; its `ttl_ms` must then outlast the reply.
- `unless_replied: true` (with `utterance_id`): at the step where the hand-over
  would go out, if a reply **to that utterance** started, the server does not
  hand over and answers `covered` with that `reply_id` (and the text so far).
  With checks enabled (the default for `never` and `when_addressed`), Assist
  can check an answer and send a correction with `sage.inject`. In default
  `always` calls, the client library does not use these flags: it sends plain
  hand-overs, which no reply covers, and compares the agent's answer with the
  model's completed reply before returning it (an answer the model already
  gave is withdrawn with `sage.cancel`). In either mode a promise
  ("let me check") can trigger a retry. Outside default calls, retries use
  `unless_replied_after: <that reply_id>` — covered
  only by a reply that starts after it. Always (with or without these flags)
  a hand-over is `covered` if the model has already delegated for the same
  utterance, checked atomically when it is applied. A reply that starts while
  the command is in transit is caught the same way: conditions are checked
  when the command is applied, not when it was sent.
- **Quiet** (`sage.quiet {on: true}`): the model only listens; a reply in
  progress is not cut (use `response.cancel`). Queued hand-overs stay queued
  and do not go out while quiet (they may expire). Results and injects stay
  queued and are admitted after quiet ends, unless expired. Grants are
  `rejected` reason `quiet`.
- **Barge-in is the server's decision.** `input_audio_buffer.speech_started` only marks the start of an utterance
  (it fires for echo residue and room noise too) and never means "cut the reply". Unlike the generic OpenAI
  client rule, do NOT flush playback or send `response.cancel` / `conversation.item.truncate` on
  `speech_started`. When the listener really talks over a reply the server stops it itself and emits
  `output_audio_buffer.cleared` (with `reason`) and then `sage.reply.done` with a `cause`; drop queued playback
  on `output_audio_buffer.cleared`. If generation already finished, the clear identifies the response whose
  audio is still playing. There is no second `sage.reply.done`. This holds for every `speak` mode and both `input.echo` values. The server
  never relies on a client cancel to end a reply; `response.cancel` remains for explicit client intent (cause
  `response_cancel`).
- **`response.cancel`** stops the reply in progress only; it does not revoke
  queued commands (use `sage.cancel`). On interruption, including mute and
  cancellation, discard queued playback on `output_audio_buffer.cleared`.
- **Reconnect**: commands, held replies, queued results and outstanding
  `ask_agent` calls belong to the session. A new connection is a new session:
  seed it with `conversation.item.create` text items (context_seed); answers to
  the old session's calls are given to the new one as `sage.inject`.

## 5. Clocks and deadlines

- `ttl_ms` and `expires_ms` run on the **server's clock from when it received
  the command**. Both are capped at 600000 ms, the default for injects.
  The server can queue 16 hand-overs and 16 results (including reserved
  slots for pending calls). Excess commands are rejected with `queue_full`.
- Units are released as their audio arrives (one per second of input; the
  server answers each within ~0.5 s on a 4090). Speech boundaries can lag the
  speech by up to one second (the detector works per second).
- What the reference assist does (and the traces exercise): transcribe an
  utterance on `speech_stopped` (with 0.3 s before it), drop transcripts with
  under 150 ms of voice (250 ms for stock phrases like "you", "thank you"),
  decide within the hand-over ttl (12 s; typically 0.5-2 s), hold replies for
  20 s. A new utterance supersedes injects tied to an older one, so a slow
  correction to question A is dropped once question B has started.

## 6. Meeting control, handshake and provenance (rev 2.1)

- **Mute** — `sage.mute {on}` is atomic: with `on: true` the reply in progress
  is cancelled, held replies are dropped (reason `muted`), queued grants are
  revoked, queued injects are `cancelled` (reason `muted`), queued hand-overs
  do not go out (they may expire), and agent results that arrive are kept but
  not admitted. Nothing speaks until `sage.mute {on: false}`; after that, kept
  results still need permission and must be current and unexpired. Distinct from
  `sage.quiet`, which only stops the model *starting* replies.
- **Speech permission** — Changing `speak` to `never` or `when_addressed`
  cancels the current reply and revokes all existing grants, including
  permission for pending calls, queued results and corrections. Like mute,
  this prevents a result from speaking later under an earlier grant.
- **Handshake** — `session.updated` always echoes the *effective* settings:
  `session.sage = {protocol, assists, input, units, speak, mute, quiet, interrupt_response, attention_s?, hosted_assist?, profile_set?}`.
  Changes to mute or quiet by command also emit `session.updated`. Changing
  `assists` is only accepted before the first audio; an unsupported value or
  combination (e.g. `assists: "client"` with `speak: "when_addressed"`) gets an
  `error` event (code `unsupported_sage_setting`) and the previous settings stay.
- **Held replies** — `sage.reply_held` carries `held_id`, `utterance_id`,
  `held_seq`, `expires_ms` (remaining lifetime) and `kind`. A `model` offer
  lasts 20 seconds. A newer utterance can replace it. A `result` offer also
  carries `call_id` and keeps its original utterance and held ID across later
  turns. Several offers can be open at once. Match `sage.reply_dropped` by
  `held_id` with reason `stale`, `replaced`, `muted` or `granted`.
  The server offers a result at most once. Its 20 seconds start when the
  result becomes ready, including time spent waiting before the offer.
  At that deadline an ungranted result is discarded. An open offer gets
  one `stale` drop and never reappears. Assist's fallback grant requires a
  result matching the granted turn's pending call ID.
- **Result permission** — Under `speak: never` or `when_addressed`, a model
  delegation made under a grant can speak its result for 60 seconds from
  dispatch. For a hosted or client `sage.handover`, the original grant must
  cover the call's utterance. The result must arrive strictly before both
  the dispatch deadline (dispatch + 120 seconds) and
  `grant_time + ttl_ms / 1000 + 120` seconds. With the default hand-over
  TTL this is 132 seconds after the grant. A model reply using that grant
  does not restart the clock. A covered result may speak for 60 seconds
  **from arrival**, even across newer utterances. Playback, speech and quiet
  checks still apply. Expiring permission does not start a new offer window.
  Client hand-overs can dispatch without a grant and do not consume one.
- **Corrections** — A single correction can also
  use the grant for 60 seconds after a completed model reply. Send
  `sage.inject` with `correction_of` set to that reply ID and the matching
  current `utterance_id`. Mute revokes this permission.
- **Provenance** — `sage.reply.done` carries `source: {kind: model | result |
  inject, call_id?, command_id?}`, and `sage.unit.admitted` entries are typed:
  `{kind: result | inject, id}`; a client can tell its own corrections and
  read-backs from the model's answers. Hosted corrections have source
  `{kind: inject}` without the private command ID.
- **Dispatch** — the authoritative event to act on is
  `response.function_call_arguments.done`; it carries `sage: {origin,
  utterance_id, reply_id?, command_id?}`, and so does the matching
  `response.output_item.done`.
- **Audio alignment** — each `sage.unit` and `sage.utterance` carries
  `client_samples: [start, end)`: the range of the client's own input samples
  (at the client's rate, counted from the first append, end exclusive)
  consumed for that second; filler seconds have `client_samples: null` and
  `voice_measured: false` (their `voice_ms` is 0).

## 7. `sage.unit` (opt-in: `session.update {session: {sage: {units: true}}}`)

```json
{"type": "sage.unit", "seq": 812, "input_seq": 64, "source": "audio", "utterance_id": "utt_7", "action": "speak",
 "reply_id": "item_3", "text": " Paris", "end_of_turn": true, "speech_done": false, "queued_audio_ms": 1240,
 "client_samples": [1512000, 1536000], "n": 64, "voice_measured": true,
 "user_speaking": false, "voice_ms": 0, "quiet": false, "forced": null, "admitted": [],
 "evidence": {"raw_rms": 0.034, "clean_rms": 0.003, "speech_probability": 0.08,
              "plain_probability": 0.02, "plain_ms": 0, "playing": true,
              "playing_source": "report", "aec": true, "echo_guard": false}}
```

`utterance_id` on a unit is the listener's current (or last) utterance; `reply_id` is whatever reply is playing in
that second. They are NOT a pairing: during an interruption the unit carries the interrupting utterance next to the
reply being interrupted. The utterance a reply answers is `sage.reply.done.utterance_id` (and `reply_start`'s,
where present); a reply that started before an utterance began cannot be its answer.

`voice_ms` is the speech detector's clear-voice time in that second
(`gate.plain_ms`; 1000 when gating is off). `queued_audio_ms` is the server's
estimate of reply audio sent but not yet played (it assumes real-time playback
from the first chunk).

The same `evidence` object appears on every unit and on interrupted replies.
`raw_rms` and `clean_rms` are linear levels on normalized PCM before and after
server echo cancellation, before resampling and speech gating. AEC processes
complete 10 ms frames and buffers the remainder, so `raw_rms` can lead
`clean_rms` by less than 10 ms. They are equal when the server
did no cancellation (`aec: false`).

When the active reply has accepted playback reports, unit evidence and any
corresponding `sage.reply.done` evidence include `playout_offset_ms` and
`playout_offset_reports`. These are the signed median and count of accepted
reports so far for that reply. Each offset is
`1000 * (at_sample - placed_start) / mic_rate - played_ms`.
Positive values mean playout trails the placed reference. Reports never
move scheduled audio. The server uses the median of up to five accepted
acoustic delays and ignores changes of 40 ms or less. At a new reply it
leaves 160 ms of delay where possible, preserving an adapted direct path
for shifts up to 100 ms. A change in effective placement over 100 ms
restarts AEC3. During an unshifted reply, an estimate above 400 ms can
also switch AEC3 once to delayed render history and restart it without
moving the scheduled reference.

During raw playback, both barge-in and talk-over-tail require `near_end`.
Barge-in normally requires 200 ms of unamplified speech with peak probability
at least 0.90. During confirmed near-end speech over playback with cleaned
RMS at least 0.025, the minimum falls to 96 ms, or 64 ms at probability
0.98 or higher. This allows for speech starting late in a one-second unit.

The server searches up to 1.5 seconds of delay against the **raw** mic.
It measures coherence within 200 ms of the estimated delay, using
0–400 ms until the delay locks.
`phase_peak` reports the peak phase correlation. `coherence` (also emitted
under the legacy key `echo_fraction`) is mean magnitude-squared coherence
from 300 Hz to 4 kHz using 40 ms Hann windows with 50% overlap.

Across replies, coherent seconds train a smoothed clean-to-render power
ratio for broadband audio and two low voice bands. `residual_band` identifies
the band with the strongest qualifying excess (`full`, `80-300` or
`300-600` Hz). `predicted_residual_rms` is its expected clean RMS and
`margin_db` is the measured excess in dB. Prediction has a 0.002 RMS floor.
With active render, prediction starts 6 dB below the raw mic and switches
to the learned ratio once trained.

When aligned render RMS falls below 0.01, the detector ignores coherence.
It applies the last learned ratio (unity before training) to the weak
render plus the previous window's room tail. The tail estimate integrates
a linear decay in power over 400 ms after playback stops. Quiet windows
never update the learned ratio.

The following thresholds apply to the whole second's clean RMS and the
strongest qualifying band's margin for active render with a known delay
or for quiet render. A continuing voice can also pass if clean RMS stays
at least 0.020 and at least half the previous near-end level.

| Render | Coherence | Prediction | Clean RMS | Margin |
| --- | --- | --- | --- | --- |
| Quiet | Ignored | Any | > 0.020 | > 10 dB |
| Active | < 0.45 | Any | ≥ 0.006 | > 4 dB |
| Active | < 0.45 | Startup, raw RMS ≥ 0.040 and phase peak < 0.070 | ≥ 0.006 | Any |
| Active | 0.45 to < 0.70 | Startup | > 0.040 | > 7 dB |
| Active | 0.45 to < 0.70 | Trained | ≥ 0.006 | > 10 dB |
| Active | 0.45 to < 0.70 | Trained | > 0.020 | > 7 dB |
| Active | 0.70 to < 0.75 | Trained | > 0.006 | > 15 dB |

When clean RMS is at least 80% of raw RMS, cancellation removed at most
about 2 dB. At startup, echo alone can then clear the 4 dB margin.
For active render with a known delay and coherence below 0.45, this
disables the weak-phase exception and raises the clean RMS requirement
to > 0.040. A trained detector can still accept clean RMS ≥ 0.006 with
a margin above 7 dB.

Without a delay lock, weak correlation alone cannot distinguish speech
from misaligned echo. Active render then uses the stricter 0.45 to < 0.70
rules even below 0.45.

During raw playback, speech more than ~6 dB below the echo may not interrupt.

The service setting `aec_delay_ms` supplies the initial AEC3 delay hint
(default 180 ms). The render stream starts with the first generated audio chunk.

With server-side cancellation (`input.echo: "raw"`), a talk-over-the-tail cut also needs a cleaned level of at
least 0.02 rms: after generation has ended, quiet residual echo near a reply's end otherwise clipped answers, and a
soft interjection loses little by letting the reply finish. On the final generation step of an existing
reply, confirmed near-end speech with plain speech probability ≥ 0.90 can also cut playback. The remaining
duration then includes the final audio chunk awaiting transmission.

The service setting `tail_min_remaining_s` (default 0) stops talk-over-the-tail from cutting a reply when no
more than that many seconds of it remain unplayed (from playback reports, else the send-time estimate).
On a listening step with a fresh report showing playback still pending, the
server estimates the time remaining when sustained near-end speech began by
adding the detected speech duration. This requires at least 400 ms of plain
speech, peak probability at least 0.98 and cleaned RMS at least 0.08. Barge-in
is unaffected. 0.3 is recommended for raw phone sessions: early in a session the canceller may not have converged,
and residual echo at a reply's very end otherwise clipped answers mid-word; a real interjection there loses
at most that much.

`speech_probability` is the detector's
peak probability on the amplified signal. `plain_probability` and `plain_ms` describe the unamplified
signal. Missing detector measurements default to zero. `playing` is the
playback state supplied to the gate, from a fresh playback report
(`playing_source: "report"`) or the send-time clock (`"estimate"`).
`echo_guard` is true only when the guard zeroed this second of audio.
