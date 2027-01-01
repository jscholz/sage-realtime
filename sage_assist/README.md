# sage_assist

An optional Python client for [sage.2](../docs/protocol/README.md). The
server hears the audio and controls when it speaks. The client can transcribe
the listener, ask a second model for help, check an answer, listen for a name
and answer the voice model's own requests. It uses only the public wire events.

You can install just the Python 3.11+ client from a checkout with
`pip install /path/to/repo/sage_assist`. This pulls in NumPy, HTTPX and
websockets. Torch and the Sage server are unnecessary. The server extras depend on this
same client distribution. For the WAV demo, run `pip install './sage_assist[demo,whisper]'`
from the repo root. The extras add soundfile and faster-whisper respectively.

Try a recording against a running server and a chat completions endpoint.

```sh
python -m sage_assist.demo --server ws://localhost:18080 \
  --llm-url http://localhost:8080/v1 --model local \
  --whisper /path/to/whisper --device cpu --wav question.wav
```

The demo prints transcripts, decisions and replies. It waits 30 seconds
after streaming the file (`--wait`). Use `--llm-key-env MY_KEY` to select a key.
Whisper defaults to English. For another language, use a multilingual
model and e.g. `--whisper small --language fr` or pass `language="fr"`
to `WhisperTranscriber`.
Without a local directory faster-whisper may download the model.

## Choose an LLM

Use one JSON object below as the value of `assist.llm` in your service config.
Sage listens on port 18080 by default. The LLM must serve Chat Completions
at `/chat/completions` under the chosen base URL. A remote provider receives
transcripts, questions, replies and, when enabled, camera frames.

**Ollama** runs locally without a key. Start Ollama and run `ollama pull llama3.2:3b`.

```json
{"base_url": "http://127.0.0.1:11434/v1", "model": "llama3.2:3b"}
```

**OpenRouter**

```json
{"base_url": "https://openrouter.ai/api/v1", "model": "openai/gpt-4o-mini", "api_key_env": "OPENROUTER_API_KEY"}
```

**OpenAI or a compatible gateway** (adjust the URL and model for your gateway)

```json
{"base_url": "https://api.openai.com/v1", "model": "gpt-4o-mini", "api_key_env": "OPENAI_API_KEY"}
```

Set the named variable in the server environment. In both `assist.llm` and
`assist.auditor.llm`, `api_key_env` takes precedence over literal `api_key`.
A missing or empty named variable raises an error. Omit both for keyless use.
The demo, replay and benchmark CLIs send a key only with `--llm-key-env NAME`.

## A session

```python
import asyncio
from sage_assist import (Assist, OpenAICompatibleDecider, RealtimeLink,
                         WhisperTranscriber, reference_agent)

async def talk(chunks):
    stt = WhisperTranscriber("/path/to/whisper", device="cpu")
    llm = OpenAICompatibleDecider("http://localhost:8080/v1", "local")
    link = await RealtimeLink.connect("ws://localhost:18080")
    assist = Assist(link, stt, llm, agent=reference_agent(llm), log=print)
    reader = asyncio.create_task(assist.run())
    try:
        async for pcm in chunks:  # live 24 kHz mono signed PCM16, little endian
            await assist.append(pcm)
    finally:
        reader.cancel()
        await asyncio.gather(reader, return_exceptions=True)
        await link.aclose()
```

Keep streaming through the reply. Use one reader per connection. For audio
playback or your own event routing, wrap the link's event iterator and
forward each event unchanged. Flush playback on `output_audio_buffer.cleared`.
After reconnecting, create a fresh Assist and call
`await assist.reseed([("user", "Hi"), ("assistant", "Hello")])` before
sending any audio. Sage treats those messages as context. When the link
ends, Assist cancels outstanding work.

## Profiles and hooks

Pass a session profile to `Assist(link, stt, llm, profile=profile)` or use
`Assist.connect` to also send it in the opening settings.

```python
from sage_assist import Assist, Profile

profile = Profile(agent={"name": "Robin", "aliases": ["Rae"]},
                  user={"name": "Alex", "role": "editor"},
                  abilities="read the user's calendar and expenses",
                  about="The team works in London.", context="meeting",
                  notes="Guests include the design team.")

def public_lines(text, *, user_name):
    public = []
    private = []
    for line in text.splitlines():
        if line.startswith("Private:"):
            private.append(line.removeprefix("Private:").strip())
        else:
            public.append(line)
    if private:
        show_on_private_screen(private)  # Implement this in your application.
        public.append(f"I've put the details on {user_name}'s screen.")
    return "\n".join(public)

async def meeting(url, stt, llm, agent):
    return await Assist.connect(
        url, stt, llm, agent=agent, profile=profile,
        on_decision=print, result_filter=public_lines,
        request_wrapper=lambda query, context: "For the meeting participants: " + query)
```

Only `agent.name` is required. If `user.name` is missing or blank,
`profile.user_name` and the prompts use "the owner". The supervisor and
answer checker receive `context` (default `"call"`) and optional free-text
`notes`. In a `"meeting"`, other people are present and the user may be
talking to someone else.

The agent name and aliases become transcription
hints and wake names. Pass `names=[]` to disable them or give an explicit
list. With wake names, `Assist.connect` selects `speak="never"` and grants
held replies when addressed. A grant follows the utterance through a hand-over.
Its result can speak for 60 seconds after arrival, even during a later turn.
If a server still offers a held reply for that granted turn while its applied
hand-over is pending, Assist grants the specific held ID. Mute clears this permission.

An addressed grant opens a follow-up window. Pass `attention_s` to `Assist`,
`Assist.connect` or `Profile` (default 20 seconds, 0 disables it). An explicit
constructor value or assignment to `assist.attention_s` takes precedence over
later profile and settings echoes. Assignment only changes this client.
`Assist.connect(attention_s=...)` also sends the value to the server. To follow
server updates, use the profile or `settings={"attention_s": ...}` and omit
the constructor override.

A follow-up must start within the window measured from the end of the last
reply, or the granted utterance if there was no reply. It can overlap an
interrupted reply by up to two seconds. Each grant restarts the window.
Mute, quiet and standalone dismissals such as “never mind” close it.

- With an active supervisor and decider, or in merged audit mode, the
  judgment decides. The supervisor receives `attention: true`. An addressed
  statement can qualify when the decision is `answer` or `delegate`.
  A `leave` stays held and does not extend the window.
- Without that judgment mode (supervision disabled or no decider),
  `sage_assist.wake.follow_up()` accepts only questions and requests, using
  punctuation, opening words and “please”. “The cardboard rocket is ready”
  fails this check.

The wake name always works. Outside the window, opt in to
`judged_address=True` (server `assist.judged_address`) to let an `answer` or
`delegate` judgment grant an unnamed turn with reason `judged`. Inside the
window, follow-up grants report `decision="grant", reason="attention"`.

Assist grants each held reply ID once. An utterance can have several,
including the voice reply and a later agent result. If nothing is held,
Assist waits `plain_grant_delay` (one second by default) for a held reply.
If none arrives and the utterance still qualifies and has had no grant,
Assist sends one plain grant so the voice can answer at its next free second.
Switching to `always` releases the current utterance’s waiting hand-over
and discards any older ones.

The profile supplies background to the supervisor,
answer checker and reference agent. A custom agent sees `request.profile`.
Describing abilities does not connect tools or give the checker access to
private data. Use a Decider with access to the relevant information.
The default is `tell_model="none"`. In a comparison, the voice model
invented the owner's calendar in 4 of 8 runs with profile seeding and
0 of 8 without it. Set `tell_model="seed"` to include a short description in the voice model's
starting context. The server seeds once at first audio using the latest accepted profile.
Later changes do not seed the model again. See the [wire settings](../docs/protocol/README.md#session-profile).

Use `await assist.update_profile(new_profile)` to replace the entire profile
mid-session. The method sends the update. Decisions and derived wake names
change when Assist processes the server's confirmation. Rejected updates
leave the previous profile active. Explicit
`names` still take precedence. On reconnect, pass the latest profile to
`Assist.connect` or use `await assist.reseed(items, profile=new_profile)`
before audio. Both send the profile via `session.update`. Updates after
audio starts leave the voice model's existing context intact.

* `on_decision(event)` receives the logged decision plus `user_name`,
  with `decision`, `reason`, `utterance_id` and `query`. This includes grants,
  held requests, retries, checks and corrections. Async observers run as tasks.
* `request_wrapper(query, context)` returns the request to send. Context holds
  `utterance_id`, `latest`, `conversation`, `user_name` and `profile`, and in
  default calls `voice_reply` (what the voice has finished saying in reply). The wrapper runs
  before a hand-over command and before native or speculative agent calls.
  Each retry runs the wrapper again.
* `result_filter(text)` returns the text for function outputs and injected
  corrections. Declare a `user_name` keyword parameter to receive the resolved
  name, also available as `assist.user_name` ("the owner" without a profile).
  Both hooks may be synchronous or asynchronous. If either raises, Assist
  logs a warning and uses the original input. If you answer
  function calls outside Assist, apply your own filter there.

The client tracks completed, interrupted and cancelled model replies per
utterance. If another speaker cuts off a promise or refusal, the client
immediately requests help for the original utterance. A completed promise or
refusal can still trigger a hand-over after another reply. When checks are
on, a claim about personal data gets an answer check even when the supervisor
chose to leave the turn alone, and the checker also runs for granted meeting
replies. The English patterns cover common sources such as mail and
calendar entries and use the abilities text for extra topics. Checks are off
in default calls. See [Answer checks in calls](#answer-checks-in-calls).

## Replay a call

```sh
python -m sage_assist.replay --server ws://localhost:18080 --wav call.wav \
  --transcripts t.jsonl --profile p.json --speak never --frames frames \
  --llm-url http://localhost:8080/v1 --model local --trace trace.jsonl
```

Install the demo extra for WAV input. `--transcripts` reads JSONL with one
object per utterance. Each object requires `start` and `end` (numbers in
seconds from the beginning of the WAV, fractions allowed) and `text`
(the transcript as a string). No optional fields are interpreted. Extra
fields such as `confidence` or `utterance_id` and blank lines are ignored.

```jsonl
{"start":0.2,"end":1.6,"text":"Hey Robin, what's on my calendar?"}
{"start":3.1,"end":4.25,"text":"Just Friday afternoon."}
{"start":8,"end":9.5,"text":"Thanks, Robin."}
```

Replay assigns each row by its midpoint, including the start and excluding
the end of the server utterance. It joins matches in midpoint order with
spaces and submits the text through `ExternalTranscripts`. Unmatched rows
are skipped.

Alternatively pass `--whisper DIR` with the Whisper extra. Omit both to
observe the voice without transcription. Use the profile object alone in
`p.json`. Speaking defaults to `always`. With `--speak never`, profile names
enable wake grants. Optional JPEG filenames give elapsed seconds, e.g.
`0.jpg` and `2.5.jpg`.

The tool selects client assists and prints JSON lines including decisions,
commands, receipts, function calls and replies. `--trace` saves the same
records, which may include private text. Supply `--llm-url` for supervision,
checks and reference agent answers. Without it, function calls remain
unanswered. Set `--wait` to change the 30 seconds of listening after playback.

## Bring your own pieces

* **Transcriber** implements `async transcribe(audio, *, utterance_id, hints)`
  and returns `Transcript(utterance_id, text, confidence=None)`. An
  `AudioChunk` holds PCM bytes and their rate. `AudioChunk.float32` is
  false for little-endian signed 16-bit PCM and true for little-endian
  32-bit floats in [-1, 1] (the 16 kHz demo). `UtteranceCutter` uses the
  server's sample ranges, with 300 ms of padding at speech boundaries.
  Use `assist.append` and set `rate` on Assist to the client's PCM rate
  (default 24000). Every 20 seconds of open speech the cutter sends
  another chunk under the same ID. Return just that chunk's text.
  Assist combines the chunks into revisions of one conversation entry.
* **Decider** implements `async complete(messages, *, schema=None,
  options=None, timeout_s=None)` and returns `Completion(text)`. Messages
  use OpenAI roles and text or image parts. A relay can pass
  the schema and options through. The supplied adapter tries plain JSON
  prompting on HTTP 400. Set defaults with `extra` and override them with
  `supervisor_options`, `check_options` or `reference_agent(llm, options)`,
  for example `{"reasoning_effort": "low"}`. Supervisor temperature
  defaults to 0 and answer temperature to 0.3.
* **SageLink** supplies `events()` in sequence order, `async send(event)`
  and `async aclose()`. Negotiate client assists and units before audio.
  RealtimeLink does that handshake and keeps reading while you await
  `link.command(event)` or `link.wait(event_id)`. Pass `final=False` to
  accept a queued receipt. Commands time out five seconds after their
  TTL, and standalone waits default to 17 seconds. Override with
  `timeout_s`. For receipts alone, connect with `consume_events=False`
  to skip buffering events. Assist itself needs the event stream.
  Reuse the same `event_id` when retrying a command.

For streaming STT, pass an `ExternalTranscripts()` as the transcriber and
call `source.submit(Transcript(uid, text))` on the asyncio loop. Use the id
from `sage.utterance`. Supply `on_utterance(event)` to Assist for both
boundaries or `on_event(event)` for all events. Hooks can be synchronous
or async and run inline. External mode keeps no PCM, so audio can go
directly to the link. Unknown IDs are dropped. Text submitted before
the last unit waits up to 30 seconds. Text can also arrive after another
utterance. A revision supersedes an unfinished decision. It cannot recall a
grant or a request already sent. Send stable text for actions with side effects.
Late delegates for a previous utterance carry `ttl_ms=2000`. In default
calls every hand-over keeps the default 12 seconds instead.
Only the current utterance gets one retry on expiry. Default calls retry
twice, for any utterance.

For live typed messages sent after audio starts, keep the sent texts in
a FIFO deque. The server sends the ID without the text. Pair them in
the hook passed as `on_utterance` to Assist.

```python
from collections import deque
from sage_assist import Transcript

typed = deque()  # append each live user text before sending it

async def on_utterance(event):
    if event.get("source") == "text" and "ended_seq" not in event:
        await assist.transcript(Transcript(event["utterance_id"], typed.popleft()))
```

Pass your own `async agent(request) -> str` to answer `ask_agent`. The
request contains the call id, query, utterance id, form and up to three
(age in seconds, JPEG bytes) pairs. Set `camera=True` and send JPEGs with
`await assist.frame(jpeg)` to share them with the agent and answer checks.
Omit the agent to handle function outputs elsewhere. Early hand-off is off
by default. Enable it only for agents safe to run speculatively, since a
call may start on the model's words before it issues a function call.

`supervisor`, `promises` and `voice_filter` default to true. The effective
speech mode sets the default for `checks` as described below.
Without a Decider
you can still use transcription, wake names and your own agent. For wake
names use `assist = await Assist.connect(url, stt, llm, names=["Robin"])`.
This forces `speak="never"` in the handshake. Close `assist.link` when done.
If supplying your own link, negotiate `speak="never"` before constructing Assist. Grants always name a held reply. Use `await assist.mute(True)`
to mute and `False` to resume. This uses session settings so the client sees
the effective state. A raw `sage.mute` receipt alone omits the switch value.
The optional synchronous `log` callback sees decision dictionaries, commands,
outcomes and errors. These can contain conversation text.

## Timed transcripts and canceller warm-up

If your own speech-to-text produces lines with times, let
`sage_assist.observations.TranscriptMatcher(rate, overlap=True)` attach them to
utterances. Give each line `start` and `end` in seconds of audio sent to the
server (the clock of `client_samples`), feed the matcher every `sage.unit` and
`sage.utterance` event, and submit what `observe()` returns.

On a session that cancels its own echo, the server protects the first seconds
of reply playback while the device canceller adapts (`echo_warmup_ms`). The
model does not hear the microphone in those seconds, and each protected
`sage.unit` has `evidence.warmup: true`. Your recogniser still hears the leaked
reply. The matcher never attaches a line whose audio lies mostly in protected
seconds. `matcher.warm(line)` tells you which pending lines to discard, and
`matcher.dropped` lists the lines it refused, for your log. Do not show them as
the listener's words.

## Answer checks in calls

**Integrators need no changes.** With `speak="always"` and `checks` unset, the
rule is: the voice answers, and when the supervisor delegates, the backend is
always asked. Its answer is spoken unless the voice already gave it.
Assist skips answer checks and never sends `correction_of`.

Every hand-over Assist sends in such a call (a supervisor `delegate`, a `tool`
from the merged audit, a personal request, a retry after a promise or a cut
reply) is a plain `sage.handover`, without `unless_replied` or
`unless_replied_after` and with the default 12-second lifetime. It goes out whether the voice is
silent, speaking, cut off or finished, and whatever it said. No reply covers
it. The server applies it when the voice is not speaking. Each utterance
gets one hand-over. If one is already out (a personal request, a promise
retry), the supervisor adds nothing, and after a delegation a promise or a
cut reply triggers no retry. The server applies a hand-over only when the
voice is not speaking, so one sent during a long reply can expire after its
12 seconds. Assist then sends it again, up to three attempts in all (about
36 seconds), also when the utterance is no longer the current one. Each
expiry logs `assist.handover_failed`, and the last one is final. An expired
command never became a call, so the agent is still asked once.

When the agent's answer is ready, Assist looks at the model replies to that
utterance that completed (not cut replies, results or injects):

* None: the answer is returned as the function result and spoken, with no
  extra delay.
* A local test comes first, and it never withholds. The answer is spoken
  without asking the decider when the utterance has no transcript or when
  `classify_reply` calls what the voice said a promise or a refusal (bare
  fillers such as “Okay.” or “Sure.” count as promises there). Length is
  no test: a one-word answer such as “Rome.” can be correct and is
  compared. Only a completed reply to a known question that is neither a
  promise nor a refusal reaches the decider.
* Otherwise the decider gets one short question with the user's words,
  the voice's replies joined, and the agent's answer, and returns
  `{"speak": true|false}` (`prompts/compare.txt`, `supervisor_options` apply).
  It answers false only if the voice already answered correctly and the
  agent adds nothing material. A filler, a promise, a refusal, a question
  back, a partial answer or a different answer gets true.
* True: the answer is spoken, as a second answer after the voice's own.
* False: the result is not sent. Assist abandons the call with
  `sage.cancel {target: call_id}`, so the server stops waiting for it, and
  logs decision `confirmed` with reason `backend_agrees` and the `call_id`.
* The server asks the agent at once, also while the voice is speaking, so
  the agent can be done before the voice is. Assist keeps such an answer
  until the reply to that utterance has ended (at most 90 seconds) and
  compares it then: there is nothing complete to compare with before.
* No decider, an error, a timeout or anything but a JSON object
  with `speak: false`: the answer is spoken. Two answers are better than a
  lost one.
* While the session is muted nothing is compared or withheld. The result is
  returned as before, and the server's mute rules decide what happens to it.

Run `python bench/compare_eval.py --llm-url URL --model NAME` to score the
comparison, local test included, against a real decider. It exits nonzero
if any answer that should be spoken was withheld.

Run `python bench/supervisor_eval.py --llm-url URL --model NAME` to score the
supervisor's routing decision (leave, answer, delegate, quiet, resume, and
steer or cancel in the cases with a running request) on
`bench/supervisor_cases.json`. A request that needed the agent and was not
delegated is the dangerous error, because whatever the voice says then stands;
any such error makes the exit status nonzero. `--prompt FILE` scores another
prompt on the same cases. The supervisor prompt tells the decider that the
voice cannot look anything up or identify a specific product or device, and to
delegate when unsure: in a call a redundant delegation is withheld by the
comparison above, a missing one leaves a wrong answer standing. Measured on
64 cases, two runs each: without that rule one device question ("What do these
buttons do?") was left to the voice both times; with it none were, at the same
latency.

The decider gets 4 seconds, and Assist gives up on it after 5. So the
comparison delays an answer by 5 seconds at worst, and by the decider's
usual second or two otherwise. An answer with nothing to compare is not
delayed at all.

A reply that completes while the comparison runs is not part of it. A new
utterance does not stop the comparison, and its verdict still applies.
The `request_wrapper` context has `voice_reply`, the completed replies so
far, in calls.

A promise such as “let me check” that the supervisor left alone still gets
the usual retry, and so does a promise or refusal that was cut. The voice
has made a commitment, so that retry is unconditional too: a later filler
does not cancel it. A second promise for the same utterance sends nothing
while the first call is outstanding or after it was answered. Their answers
go through the same comparison.

`answer_call(call_id, text)` is for integrators that answer `ask_agent`
themselves, without an `agent` callable. It returns `True` when the answer
was delivered. In a default call it runs the same comparison for a call
that came from Assist's own hand-over. It can therefore take up to the
5 seconds above before it returns, and it can withhold the answer: it then
returns `False`, and the log has decision `confirmed` with reason
`backend_agrees`. Await it outside the event handler, or run it as a
task, so that events keep flowing meanwhile. A second `answer_call` for
the same call compares nothing and returns the first outcome.

Each utterance gets its own transcript and supervision. A new utterance
does not cancel a dispatched hand-over, regardless of how long the voice
spoke before the interruption. As with existing hand-overs, the result can
be spoken after the user has moved on. If the model answers the follow-up
itself, the user can hear two answers.

Requests about the user's own data do not wait for the supervisor. When a
transcript, or a revision of it, passes the local test that meetings already
use at the grant (`personal_request`: calendar, mail, files and similar
words, or a topic named in the profile's `abilities`, asked about as the
user's own), Assist hands it over at once, as the same plain command, and
the supervisor is not asked about the utterance. The voice model cannot
know this data, and the supervisor needs a second or two. The log shows
decision `delegate` with reason `personal-request`. Each utterance gets one
such command: a later revision does not send another, and the agent keeps
the words of the first. The answer goes through the same comparison, so a
correct native answer is not repeated and anything else is followed by the
backend's. Set `personal_handover=False` to turn the early hand-over off,
together with the meeting hand-over at the grant. The supervisor then
decides about these requests like any other.

The voice usually starts to answer about a second before the words of the
question are known, and the server hands nothing over while a reply is being
spoken. Left alone, the listener hears an invented answer in full, the agent
is asked only after it, and the true answer follows as a correction. So for
these requests Assist also stops the voice's own reply: with the hand-over
it sends `sage.cancel` for the reply being spoken to that utterance, and
for any further reply the voice starts before the agent's answer is back
(decision `silenced`, reason `personal-request`, with the `reply_id`). The
listener hears the first word or two cut off, then the agent's answer. The
agent is asked two seconds after the transcript instead of after the
invention. After a stopped reply the model's last words are half a sentence,
and it has been heard to finish that sentence instead of reading the answer
("…is at 3", then "p.m. on Thursday."). So the answer to such a request is
not returned as the call's function output but as `sage.inject` with the
`call_id` and an instruction to say it from its first word; the reply that
reads it has source `inject`, and `assist.result` keeps the `call_id`. Set
`personal_interrupts=False` to let the voice finish. Not in meetings, and
not while muted.

Accepted consequences in default calls:

* Every supervisor delegation costs a backend call, even when the voice
  was right.
* When the voice replied and the backend answered, there is one more short
  decider call, and the backend's answer waits for it.
* If the comparison says speak, the user hears a second answer after the
  voice's.
* Asking the same question again gets the backend's answer again. Each
  utterance is compared with the voice's replies to that utterance only, not
  with results spoken earlier. A repeated question is treated as a request
  to hear the answer.
* A wrong or made-up answer that the supervisor did not delegate still
  stands. Nothing checks it.
* A result can be spoken after the user has moved on.
* The user can hear two answers if the model also answers a follow-up itself.
* With `audit="merged"`, a `tool` decision that arrives after the next
  utterance began is not sent. This is unchanged.
* An integrator's own correction handling (a "corrected" verdict, filters
  applied to an injected correction) is reached only outside call mode, or
  with `checks=True`. Test it there.

The log shows each case. A delegation is an `assist.decision` with decision
`delegate` or `tool`, followed by the `sage.handover` command. A withheld
answer has decision `confirmed`, reason `backend_agrees` and the `call_id`,
followed by the `sage.cancel` command. A suppressed merged `say` is an
`assist.dropped` with reason `call_mode`. Decision `covered` with reason
`model_replied` no longer follows a delegation made in a call. It remains
for a conditional command that was sent while the session was a meeting and
was covered after it became a call, where a cut reply also still gets
decision `retry` with the reply's end reason.

`checks=True` selects the legacy checker with its checks and corrections.
There is no switch back to "a completed reply covers the delegation".

The rule follows a call in which the user asked what the buttons in the
camera picture do, which the voice cannot answer. The supervisor delegated
three times. Each time the voice had completed a reply first: two fillers
and then an invented answer. Under the earlier rule a completed reply
covered the delegation, so the backend was never asked. Any completed
reply, however empty or wrong, cancelled the supervisor's decision.

Skipping checks follows three earlier call failures. Twice a correction
arrived during playback and became part of the answer. In a third call, a
reply cut after three seconds was treated as an answer to check. A new
utterance began 2.2 seconds later. The backend answer arrived 10.8 seconds
after the cut as a correction that went unspoken. The model then invented
an answer to a follow-up.

Assist reads `link.settings["speak"]` at construction (fallback `"always"`).
`Assist.observe_settings` applies `session.updated.session.sage.speak` as
events arrive, including on the hosted link. With `checks` unset, switching
to `"never"` or `"when_addressed"` enables the existing meeting checks and
grant rules. Switching to `"always"` disables checks immediately and
suppresses any pending correction. Explicit `checks=True` retains the
previous behavior across switches. Supplying only `check_options` leaves
the default intact. Hosted configurations may set `assist.checks`.

## Pauses in the middle of a request

People pause mid-sentence: “Can you check my calendar for Friday and…”,
then “…tell me if the afternoon is free”. The server closes the utterance
at the pause, so the backend gets the half sentence, and then the rest as
a second request without context.

In a call (`speak: "always"`) with the separate supervisor, when the
supervisor's decision would hand a request over and the transcript ends on
a trailing word, Assist holds the hand-over for `continuation_s` seconds
(`Assist(..., continuation_s=2.0)`; `0` turns the feature off). A request
about the user's own data, which is handed over on its transcript without
the supervisor, is held in the same way (“What's on my calendar for…”).
Then one of these happens:

* The next utterance begins in time. Its transcript is joined to the held
  words (`held + " " + new`), the supervisor is asked once about the joined
  text on behalf of the new utterance, and its decision is acted on at
  once, even if the joined text still ends on a trailing word. Joined words
  about the user's own data are handed over at once, without the
  supervisor, as any such request. The half sentence is never sent.
* Nobody goes on. The held hand-over is sent as it was, unless it is no
  longer wanted by then (muted, quiet, revised, or already asked by the
  voice): then it is dropped and logged.
* The voice answers during the wait. That covers nothing: the request
  still goes out when the wait ends, as a plain hand-over, and the agent's
  answer is compared with what the voice said, as in
  [Answer checks in calls](#answer-checks-in-calls). (With `checks=True`
  the hand-over is conditional, and a completed answer covers it as it does
  there without a hold.) A promise (“Let me check.”) that finishes ends the
  hold at once: the held words are handed over then. A reply the user cut
  by talking on, promise or not, does not end the hold: the words that
  follow still join, and otherwise the held request goes out when the wait
  ends. A held request about the user's own data waits through a promise
  too.

A request is held once and joined once. Words after a join, or after a
hold that ended in any other way, are a request of their own. The next
utterance must start within `continuation_s`, and its transcript must
arrive within 8 more seconds. Closing the session cancels the wait.

Meetings (`speak: "never"` or `"when_addressed"`) and the merged and
shadow audits never hold: there `continuation_s` changes nothing.

A trailing word is the last word after removing closing punctuation. A
transcript that ends in “?” or “!” is never held, whatever its last word,
so the rule depends on a recogniser that punctuates questions. The list is
fixed and English only (`sage_assist.wake.TRAILING`): and, or, but,
because, if, when, which, um, uh, er, hmm, a, an, the, my, your, to, of,
for, with, about, from, by, at, is, are. Transcripts in other languages
are never held.

The limits:

* **This repairs the hand-over. It does not stop the voice from starting
  to answer at the pause.** Grants and the model's own replies are not
  delayed.
* A complete sentence that ends on a listed word without a question mark,
  such as “Tell me what this is for.”, is handed over up to
  `continuation_s` later.
* If the voice answers the half sentence during the wait and the user
  then goes on, the joined request is handed over all the same. The
  agent's answer is compared with the replies to the new utterance only,
  not with that earlier one.
* A joined request is always handed over. If the supervisor's verdict on
  the whole sentence is not a hand-over, the joined words go to the backend
  as they are (`delegate`, reason `joined`), because the first half was
  already judged to need it. After a revision without a join, the
  supervisor's verdict on the fuller words decides.
* A continuation adopts held words only while they are still wanted. If
  they were revised, or the session was muted or made quiet meanwhile, the
  hold is dropped with that reason and the new utterance is judged alone.
* If the continuation's own transcript is later revised to nothing, the
  joined request is not sent.
* The wait starts at the supervisor's decision, not at the pause. If the
  next utterance has already begun by then and has no words yet, the
  request still joins it, and waits up to 8 seconds for those words. A
  noise that opens an utterance without words costs the same 8 seconds.
* The words that follow are joined without checking that they belong to
  the same request.

The log has two `assist.decision` entries with reason `trailing_word`:
`hold` (after the `delegate` entry it holds back, with the held query) and
`joined` (for the new utterance, with the joined text as `query` and the
held one as `held_utterance_id`). A held request that is not sent logs
`assist.dropped` with `decision: "hold"` and the reason `muted`, `quiet`
or `superseded`. `assist.transcript` keeps the words of each utterance as
spoken.

## Steering and cancelling a running request

An agent can take a while. Meanwhile the user may change the request
("actually make it Friday", "also include the weekend") or withdraw it
("never mind", "forget it"). By default such words are judged as a new
request. Give Assist one or both of these hooks, next to `agent`, and the
supervisor can route them to the request that is still running:

```python
async def on_steer(request, text) -> bool: ...   # may also be a plain function
async def on_cancel(request) -> None: ...

assist = Assist(link, stt, llm, agent=agent, on_steer=on_steer, on_cancel=on_cancel)
```

`request` is the same `Request` object the `agent` callable received for
that call, and `text` is the user's change as a short instruction.

A request is running from the moment Assist awaits `agent(request)` until
that returns or raises. When a new utterance is judged in a call
(`speak: "always"`, separate supervisor, not muted, not quiet) while a
request for an earlier utterance is running, the supervisor's note gains
`"running"` (the query of the most recent running request, as it was asked,
before any `request_wrapper`) and its prompt gains a passage
(`prompts/steer.txt`) that offers two more decisions:

* `steer`: the latest words change, narrow or add to the running request.
  The supervisor rewrites the whole request with the change applied ("Find
  flights from Berlin to Lisbon on Friday."); that is `text`. Assist logs
  `assist.decision` `steer` with `call_id` and `text` and calls
  `on_steer(request, text)`. **Return true only if the single answer your
  agent callable returns for that `call_id` will reflect the change.** The
  new utterance then gets no hand-over of its own: the answer arrives
  through the running call. Return false if you cannot promise that.
  Assist then cancels the running call as below (calling `on_cancel` if
  given) and hands over a new request for the new utterance, whose query is
  that rewritten request (`delegate`, reason `steer_restart`). A hook that raises counts as false and logs
  `assist.warning`.
* `cancel`: clear intent to withdraw the running request, not a mere
  "stop", "thanks" or "wait". Assist logs `assist.decision` `cancel` with
  `call_id`, calls `on_cancel(request)`, sends `sage.cancel` for the call
  and abandons it: if the agent callable still returns, its answer is not
  sent, compared or logged, and if it raises, nothing is reported.

`steer` is offered only with `on_steer`, `cancel` only with `on_cancel`. A
decision that was not offered counts as `leave`, like any invalid one.
Without either hook nothing changes: the prompt, the note and the schema
are the same as before, to the byte.

There is one answer per `call_id`, always: the running call's after a
steer, none after a cancel, and the new call's after a restart.

The limits:

* A hand-over that has been sent but has not reached the agent yet counts
  as running: the decisions are offered, and Assist waits up to three
  seconds for the call to start before it acts on one. If it never starts,
  the decision is treated like one for a call that finished.
* If the running call finishes while the supervisor is deciding, no hook is
  called: `steer` becomes a `delegate` of the rewritten request, and `cancel` becomes `leave` (both with reason `call_finished`).
  A call that finishes while `on_steer` is still deciding and then refuses
  is not cancelled either: its answer is out, and the new request follows.
* If the session was muted, made quiet, switched to a meeting or closed
  while the supervisor was deciding, no hook is called and the decision is
  logged as dropped. If the session was muted, the words were revised or
  the call was withdrawn while `on_steer` was deciding and it then refuses,
  nothing is asked again for those words.
* A later revision of the steering or cancelling words is judged anew, so
  `on_steer` can be called again for the same call.
* An answer that is being compared with the voice's reply, or filtered, has
  left the agent: it is no longer running and can be neither steered nor
  cancelled.
* After a steer the answer still belongs to the first utterance: it is
  compared with what the voice said to that one, and it is read on in parts
  under that one. The steering words do not end that reading; later words do.
* Calls you answer yourself with `answer_call` are not tracked, nor is an
  early hand-off (`early_handoff`): for those nothing is offered.
* A new request about the user's own data is handed over on its transcript
  without the supervisor, also while another request runs: it is a new
  request, never a steer.
* The voice model is not told. It may acknowledge the change in its own
  words, or ask the agent again by itself.
* Meetings (`speak: "never"` or `"when_addressed"`) and the merged and
  shadow audits never offer these decisions.

## How much of an answer is spoken

An agent's answer can be much longer than anyone wants to listen to, and
very long unbroken speech degrades (see `docs/model-limits.md`). Assist
therefore speaks a bounded part of each answer and tells the integrator
what it left out. Hand it the whole answer.

* `spoken_words=90`: the spoken part ends at a sentence end within this
  many words. A short answer is unchanged.
* If the answer closes with a question, that question is kept as the last
  thing said, because the listener is expected to answer it.
* `long_spoken_words=110` applies instead when the request asked for
  something long (the supervisor's `form: "long"`, such as "read it to me").
  Such a text is read on: when a part has been spoken to its end, Assist
  sends the next one (`sage.inject`), up to `long_parts=6` parts. A request
  whose own words ask for a reading ("read me …", "word for word", "tell
  me a story") counts as long whoever handed it over. The listener stops
  the reading by interrupting or by saying anything; an utterance without
  words, such as the reading's own echo, stops nothing. Mute and quiet
  stop it too. Assist then logs `assist.read_stopped` with the `reason`
  and the unread `remainder`. A closing question is said in the
  last part only. Each part is a reply of its own, which keeps every one
  of them under the length where long speech degrades.
* The server cuts a single result at 700 characters, so a spoken part also
  ends at a sentence before that length.
* `truncated_note=""`: a sentence said where text was left out, for example
  a pointer to where the full answer can be read. None by default.
* `spoken_words=0` switches all of this off.

Hand Assist plain text. Markdown is not removed here: list numbers such as
"1." count as sentence ends, and emphasis marks, code fences and links are
passed on as they are. A closing question longer than half the budget is
treated as ordinary text. An answer the supervisor speaks itself (`say`,
outside calls) is shaped the same way and logged without a `call_id`.

For every answer delivered, Assist logs `assist.result` with `call_id`,
`utterance_id` (when known), `spoken`, `remainder` and `truncated`, and
`part` from the second part of a reading on. The
comparison with the voice's own reply (above) sees the full answer; the
shaping happens after it. A single sentence longer than the budget is cut
inside and ends with "…". The split is by punctuation and line ends, so an
abbreviation such as "e.g." can end the spoken part. Run
`python tests/test_result_shaping.py` for the rules.

## Offline tests

Run `python tests/test_one_answer.py` for the incident and admission tests,
`python tests/test_delegate_always.py` for delegations in calls
and `python tests/test_personal_handover.py` for requests about the user's data.
`python tests/replay_one_answer.py` compares seeded event sequences with
the last revision before these call rules (its built-in baseline). Its
classes describe the differences from that revision only. The counts can
overlap.
The comparison runs with `continuation_s=0`. A second line per configuration
names what the default window changes, for each case as it is and with its
question cut at a pause, continued or not: nothing outside calls with the
separate supervisor. `python tests/test_hold_join.py` covers the hold.

Run `python tests/test_assist.py` and `python tests/test_assist_v2.py`
with the demo extra installed. The shadow comparison replays both hosted
transports with scripted model decisions. Realtime omits the supervisor
events and usually the units, so the matching /ws recording supplies the
expected decisions. The recordings cover conditional hand-overs,
corrections via inject, promise retries and grants tied to held replies.
Manual controls in the recordings stay manual. Separate scripts exercise quiet/resume and noise filtering.

## Raw microphones and SelfSpeechFilter

Browser or OS AEC uses the default `"cancelled"`. For a phone speaker with
raw capture, install the server's `aec` extra and [negotiate raw audio](../docs/protocol/README.md#integrating-a-client-audio).

```python
assist = await Assist.connect(url, transcriber, settings={"input": {"echo": "raw"}})
# From the playback callback, a few times per second and on finish or flush
await assist.playback(reply_id, played_ms, at_sample, queued_ms=remaining_ms)
```

Use the audio delta's `item_id` and the capture sample count at actual
playout. The helper sends `sage.playback` and records the same timing locally.
The filter is on for raw microphones, and for any session once playback
reports arrive, because a device canceller can let a short reply through
after a long silence. `self_speech_filter=True` or `False` overrides this.
Hosted STT receives cleaned audio. Client-side Whisper and external STT
can still hear the original mic. `SelfSpeechFilter` compares either transcript
with reply units aligned to playback reports or, if absent, generation times.
It estimates one second per unit and 300–600 ms of echo delay, looking back
500 ms from the estimated speech onset. If echo suppression preceded a first
unit with at least 900 ms of voice, it estimates onset 600 ms earlier.
Replies to the current utterance and replies starting at or after its end
are excluded.
The filter removes matching runs anywhere in a mixed transcript. A run needs
two matching words, or three if all are stop words. Matching tolerates similar
spellings and sounds and one internal recognition error between anchors. Standalone one- and
two-word repeats and short shared openings like “I think the opposite” survive.
With at least two user words following, the filter also checks one word
next to a matched run against the adjacent reply word. At line start, a
playback report can independently place a matching word at speech onset.
Common openers such as “well” and “okay” need an exact match in position.
Each removed phrase logs as `assist.stripped` with its original text. If only
stop words or punctuation remain, `assist.dropped` records the whole transcript
with `reason="self_speech"`.
The filter defaults on for raw sessions. Pass `self_speech_filter=True` or
`False` to force either behavior. Playback reports improve alignment when
audio is buffered. Without them the filter uses unit timing.

## Observing an existing client

Use `await assist.append(pcm)` and `await assist.playback(...)` when Assist
owns sending. If another component already sent them, call
`assist.observe_audio(pcm)` and `assist.observe_playback(report)` instead.
The latter returns whether the report is valid and current. The filter keeps
the original values even for invalid reports, so a false return does not imply
the report was discarded. It ignores older sample positions and played-time
regressions for the same reply, regardless of age. Use a new reply ID for a
restart. Report an empty queue explicitly with `queued_ms=0` on flush.
The server checks reply ownership, generated duration and its own capture cursor.

Assist runs on a single event loop. Synchronous `observe_*` calls apply their
effects immediately in the caller's task, even while an event hook is awaiting
other work. Await `observe_settings` to apply a settings patch. Hooks may await
tasks that call `handle` or `observe_settings`.
Use two bytes per PCM16 sample or four with `float32=True`. The cutter carries
incomplete samples across chunks. With `ExternalTranscripts`, `observe_audio`
ignores its input.

With `ExternalTranscripts()`, call `assist.observe_transcript(Transcript(uid, text))`
for each final or revision. The reader waits for the final unit when necessary.
A `session.updated` event resets omitted mute and quiet flags to false and
clears raw mode if the supplied input settings omit echo. For client patches,
`await assist.observe_settings(sage)` preserves omitted fields and accepts
optional `profile`, `names` and
`wake_enabled` overrides. `observe_profile(profile)` applies a confirmed
replacement locally. Use `await assist.update_profile(profile)` to request one.

Set `SageLink.profile_receipts` to true when the link correlates profile
responses by event ID. Both built-in links do this. Links without the
capability continue to deliver profile responses in request order.

Hosted sessions supply names, wake policy and profile metadata before
permissions change. The ordered `session.updated` event applies effective
attention, mute, quiet and speaking policy once for both links.

## Voice audit modes

Set `audit` on `Assist` or `Assist.connect`, or set `assist.audit` in the
hosted service config. Start with `shadow` to compare decisions.

In default calls, `separate` routes questions through the supervisor without
a checker. `merged` can choose `tool` for a hand-over or `leave` to let the
voice handle it. A `tool` decision always reaches the backend, as described
in [Answer checks in calls](#answer-checks-in-calls), and Assist suppresses
all `say` decisions, even before the voice replies. `shadow` logs comparisons
while the separate path acts.

* `separate` (default) uses separate supervisor and reference answer prompts,
  plus the checker when enabled.
* `shadow` runs the merged prompt alongside the separate path. Only the
  separate path can act. Both `log` and `on_decision` receive one
  `assist.audit_shadow` comparison per audited utterance, with
  `utterance_id`, `separate`, `merged`, `separate_ms`, `merged_ms` and
  `error`. Values are `leave` (no added speech), `say` (answer or correction),
  `tool` (agent routing), `quiet` and `resume`. Times cover decisions through
  any concurrent answer check, excluding agent execution and playback.
  A reply completed after the comparison gets its own `assist.audit` timing.
* `merged` uses a single chat completion for the stable transcript and
  can audit the completed voice reply once more. Voice continues independently.
  Answers and enabled corrections use the result filter. Only a native `ask_agent`
  function call with a single `query` field requests delegation from the
  auditor. The normal request wrapper and conditional hand-over still apply.
  A malformed decision or 12-second timeout is logged. Addressed personal
  requests fall back to plain hand-over. Other failures leave the voice
  alone, subject to the existing promise and grant safeguards.

The executor checks the transcript text for a separate consultation and
the revision and latest reply for a merged decision. A separate answer
check stays attached to the reply it reviewed. Muting suppresses a pending
correction. All modes deduplicate agent call IDs. Merged mode also rejects
a second distinct agent call for the same utterance.

Both experimental modes disable speculative hand-off. Set `supervisor=False`
to skip the merged calls. Use `assists: "none"` to remove hosted assistance.

The hosted `assist` object can contain these settings alongside `llm`.

```json
{
  "audit": "shadow",
  "auditor": {
    "llm": {"base_url": "http://localhost:8000/v1", "model": "local", "extra": {}},
    "options": {"temperature": 0}
  }
}
```

The optional `auditor.llm` accepts the same fields as `llm`, including
`api_key_env` and `api_key`. Omit `auditor.llm` to reuse the session Decider. `options` overrides request
defaults for merged calls only. Use an OpenAI-compatible chat endpoint with
native tools. It receives session profile, conversation and reply text.
Python callers can pass the same dictionary or a Decider as `auditor`.
Custom Deciders receive `options["tools"]` and return
`Completion("", tool_calls=(call,))` for a native function call.

Run `python bench/audit_eval.py --from-config service.json --mode merged`
and repeat with `--mode separate`. Both report class hits and median/p95
latencies across 295 snapshots in sets A–J. Errors count as misses.
The separate baseline credits delegated external work using the expected
tool label because the supervisor has a single delegation class. Neither
mode executes an agent. Add `--judge` for separate content grading of A, C
and answer-bearing J cases using `assist.llm`.
