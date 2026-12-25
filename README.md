# Sage Realtime

A real-time, full-duplex voice and camera service for
[Sage-Interaction](https://huggingface.co/internlm/Sage-Interaction), InternLM's
open omni interaction model (built on MiniCPM-o 4.5).

It listens and talks at the same time, one second at a time: you can interrupt
it mid-sentence, show it things through the camera, and it hands questions it
cannot answer itself to a second model or to your agent, then speaks the answer.

This is an independent project, not affiliated with InternLM or OpenBMB.

## What this adds to the released model

- **A clean-room runtime.** Every stage — speech gate, audio encoder, language
  model, conversation loop, speech-token model, vision encoder and the
  token-to-waveform stage (flow matching + HiFT vocoder) — is re-implemented
  here in plain PyTorch and checked against the released code, bit-identical
  where the original is deterministic. It reads safetensors files only: no
  `trust_remote_code`, no pickles at run time.
- **A service you can plug an agent into.** Several conversations per GPU,
  bounded memory (old camera frames are dropped first), a browser page, a
  WebSocket protocol, and an **OpenAI-Realtime-compatible endpoint**
  (`/v1/realtime`) on which every hand-over arrives as an `ask_agent` tool
  call. The reference client can attach recent camera frames to its agent requests.
- **Help where the model needs it**, each switchable per conversation: a nudge
  to answer after a clear question, an echo guard, voice interruption, and a
  hosted *supervisor* (any OpenAI-compatible chat model) that reads the transcript and
  can force a hand-over or a pause. See [DESIGN.md](DESIGN.md).
- **An evaluation suite** that replays recorded conversations exactly and
  scores questions answered, hand-overs, clipped or lost words, gaps and
  cut-offs (`suite/`).

## Quick start

Needs an NVIDIA GPU with 24 GB or more (32 GB for two conversations at full
precision) and Python 3.12 with [uv](https://docs.astral.sh/uv/).
Start Ollama and run `ollama pull llama3.2:3b` first, or [choose another LLM](#choose-an-llm).

```bash
git clone https://github.com/jscholz/sage-realtime && cd sage-realtime
uv sync --extra assist-whisper --extra setup
uv run --extra setup --extra assist-whisper python tools/setup_weights.py --out weights --ears      # ~19 GB, from Hugging Face
cat > service.json <<'EOF'
{"weights": "weights",
 "assist": {
   "llm": {"base_url": "http://127.0.0.1:11434/v1", "model": "llama3.2:3b"},
   "whisper": {"model": "weights/ears/whisper-large-v3-turbo-ct2", "device": "cpu"},
   "supervisor": {"temperature": 0},
   "names": [], "check_thinking": true, "early_handoff": false
 }}
EOF
uv run --extra assist-whisper python -m sage_realtime.server --config service.json
# open http://127.0.0.1:18080/
```

Use `"bits": 8` for a 24 GB card. The optional `assist` object hosts a
[sage_assist](sage_assist/README.md) client for each conversation.
Omit it or set it to `null` to run just the voice model. In that case the
default and explicit `"server"` requests report `assists: "none"` in
`session.updated`. You can skip `--extra assist-whisper` and `--ears`.
The numeric `assist` in the browser
hello or Realtime URL still controls the turn-taking nudge.

* `llm` points to an OpenAI-compatible chat completions endpoint.
  Optional `api_key_env` and `extra` supply credentials and request fields.
  `supervisor` contains per-call overrides for decisions. The demo sends
  transcripts, questions and, when enabled, camera frames to this endpoint.
* `audit` defaults to `"separate"`. Use `"shadow"` to compare the merged
  auditor before switching to `"merged"`. Optional `auditor.llm` and
  `auditor.options` configure the [voice audit](sage_assist/README.md#voice-audit-modes).
* `whisper.model` is a local faster-whisper directory, loaded once. Set
  `device`, `compute_type` or `language` as needed. Omit `whisper` for
  typed input and model hand-overs without speech transcription.
* `names` supplies transcription hints in every hosted speaking mode.
  Session names override these defaults. Wake matching runs only with
  `speak: "when_addressed"`, which requires a hosted transcriber and at
  least one name. The demo page requests this mode when both are configured.
  The page's “Check answers afterwards (legacy)” switch overrides `assist.checks` once changed in that browser.
  Fast checks use request fields from `assist.fast_check`. Enable `early_handoff`
  only if speculative demo agent calls are safe.
* The browser gets the reference agent. On `/v1/realtime` the caller
  continues answering `ask_agent` calls. Set `session.sage.assists` to
  `"client"` before audio to run all assists yourself. Hosted sessions also
  report `assists: "server"` and `hosted_assist: true` in `session.updated`.
  The `assist_hosted` capability advertises this configuration. Unit streaming
  to the caller stays opt-in.

Browsers only allow the microphone on `https://` or `localhost`; to share the
page on your Tailscale network: `tailscale serve --bg 18080`.

### Choose an LLM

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

### Service settings and migration

See [configuration scopes and policy defaults](docs/configuration.md) for
the server thresholds and session overrides. The following deprecated keys
are translated at startup with a warning. Supplying both spellings is an error.

[Known limits of the speech stream](docs/model-limits.md) records what was
measured on a running server and the rules that follow from it.

| Old service key | Current key |
| --- | --- |
| `backend` | `assist.llm` |
| `supervisor_backend` | `assist.supervisor` |
| `check_thinking` | `assist.check_thinking` |
| `fast_check_extra` | `assist.fast_check` |
| `echo_rms` | `echo_guard_rms` |
| `ears_uds` with a model object | `assist.whisper` |

A remote socket path in `ears_uds` requires replacement with a local Whisper
model. Remove the retired top-level `supervisor`, `supervisor_prompt` and
`backend_prompt` settings. Assist owns supervision and agent prompts.
Keep `frontend_prompt` as the voice model's prompt path.

### On a 24 GB card (RTX 4090)

Measured on 21 Dec 2026 with `"bits": 8`, on a 4090 that also runs a 4.4 GB embedding server:

| Setup | Callers | Worst second | Peak memory (Sage) |
|---|---|---|---|
| default (float32 sound cache, camera model) | 1 | ran out of memory | 18 GB + 1.2 GB asked |
| `"sound_cache": "float16"`, no camera (`"vision": false`) | 1 | 0.38 s | 17.5 GB |
| `"sound_cache": "float16"`, camera | 1 | 0.45 s | 18.5 GB (0.5 GB to spare: too tight for long calls) |
| `"sound_cache": "float16"`, no camera | 2 | ran out of memory | |

One conversation fits, if the card has nothing else on it. A second program
on the card (an embedding server, a local LLM) can push it over. The memory
check counts what other programs on the GPU hold, and turns a caller away
rather than running out. Per second of conversation the 4090 took a median of
0.12 s (p99 0.43 s), against 0.09 s on a 5090.

### Several conversations on one GPU

| Setting | What it does |
|---|---|
| `"batching": true` | Runs every conversation's language-model and speech-token steps for the same moment in one GPU call. With one conversation it takes the same path as without, bit for bit. |
| `"bits": 8` (or `SAGE_BITS=8`) | Loads the language model in 8 bits: about 5 conversations on a 32 GB card instead of 3, and it fits a 24 GB card. The voice is very slightly less precise; listeners preferred 16-bit by a small margin in blind tests. |
| `"max_conversations": N` (or `SAGE_MAX_CONVERSATIONS`) | The hard ceiling. It is set by memory, so measure it for your GPU and precision (each conversation holds about 2.2 GB, plus about 1.9 GB while working). |
| `assist.checks` | Defaults to off in `always` calls and on in `never` and `when_addressed` meetings. Set a boolean to override the mode default. |
| `assist.check_thinking: true` | When checks are enabled, use careful checking. Set to false to use `assist.fast_check` options. |
| `"admit_busy_max": 0.9` | Turns a new caller away when the GPU's measured load over the last 10 s, scaled up by one more conversation, would go over this share. |
| `"admit_wait_max": 0.5` | Turns a new caller away when, in the last minute, a second of audio waited longer than this (in seconds) for the GPU. |
| `"admit_memory_margin_gib": 1.0` | Turns a new caller away, the first one included, when the GPU memory peak of the last minute or two plus one more conversation would come within this margin of what this server can use. Memory held by other programs on the same GPU is subtracted. |
| `"decision": {"decode": "sampling"}` | How the voice model picks its words. Default greedy (as the released demo). Greedy can lock the model into repeating the listener word for word: on one real call it repeated all 4 lines; with sampling it repeated none in 2 of 3 runs. On the 13 recorded conversations sampling answered about as often (80–83/88 vs 83/88) and repeated itself less (0–1 vs 5), but its replies were talked over more (43–47 vs 32). |
| `"context_window": [8000, 5000]` | Tokens a conversation remembers: past the first number, the oldest are forgotten down to the second. This bounds a call's memory: about 17–18.5 GB at 8 bits with the camera on, at the full 8000. A 24 GB card shared with other programs can use, say, `[6000, 4000]`. |

The first conversation is always admitted. Callers who are turned away get
`{"type":"busy","reason":"full"|"memory"|"loaded"}`, or HTTP 503 on `/v1/realtime`.
Because the load check is measured, it adapts to the GPU, precision and
batching. The ceiling catches bursts of callers arriving faster than load can be
measured.

Measured on one RTX 5090, with speech-to-text on another GPU. "Latency" is
how long one second of conversation takes to come back; above 1 s, callers
hear stalls.

| Precision | Batching | Callers | Worst latency |
|---|---|---|---|
| 16-bit | off | 3 | 0.95 s (memory full) |
| 16-bit | on | 3 / 4 | 0.65 s / 0.76 s, but a 4th sometimes runs out of memory |
| 8-bit | off | 4 / 5 | 1.15 s / collapses (6 s) |
| 8-bit | on | 5 / 6 | 0.88 s / 1.17 s |

## The demo

The base Compose file runs Sage on GPU 0 with CPU Whisper. It uses the
host's Ollama by default. Any [OpenAI-compatible LLM](#choose-an-llm) works.

```bash
cd demo
cp demo.env.example .env
mkdir -p logs
```

Set `SAGE_USER` in `.env` to the output of `echo "$(id -u):$(id -g)"` and
`SAGE_WEIGHTS` to the directory prepared with `--ears` above. Choose an endpoint
before running `docker compose up -d --build`.

- **Host Ollama** uses `http://host.docker.internal:11434/v1`. On Linux,
  Compose maps that name to Docker's `host-gateway`. A service listening only
  on host loopback is unreachable from the container. Bind Ollama to the
  Docker bridge address with `OLLAMA_HOST=<bridge-IP>:11434` and restrict
  access to trusted clients. Pull `llama3.2:3b` or set the installed model name.
- **Other endpoints** work with a copy of `service.demo.json` named
  `service.local.json`. Set `SAGE_CONFIG=./service.local.json` in `.env` and
  replace `assist.llm` in the copy. Compose passes through `OPENAI_API_KEY`
  and `OPENROUTER_API_KEY`. Add any other `api_key_env` name under
  `sage.environment` and supply its value through the environment.
- **Optional local Qwen** uses llama.cpp. Leave `SAGE_CONFIG` unset to use
  `service.qwen.json`. Set `QWEN_MODELS` to a folder containing the
  `unsloth/Qwen4-35B-A3B-GGUF` UD-IQ4_XS shards and `mmproj-F16.gguf`.
  Both services default to GPU 0. If memory is tight, set `QWEN_GPU` to a
  second card or offload layers to CPU with `QWEN_EXTRA`. Start both with
  `docker compose -f compose.yaml -f compose.qwen.yaml up -d --build`.

Open `http://127.0.0.1:18080/` once Sage is ready. When running the image
directly, `SAGE_CONFIG` selects the config path inside the container.
The entrypoint still accepts `DUPLEX_VOICE_CONFIG` as a fallback.

## Using it from code

- Browser page: `/`
- WebSocket, own protocol: `/ws` — Python client in `sage_realtime/client.py`,
  example in `examples/talk_to_file.py`. See [the protocol](DESIGN.md#2-protocol-one-websocket-per-conversation-get-ws) for the handshake and how to answer requests without a hosted assist.
- OpenAI Realtime API: `/v1/realtime` — `tests/realtime_client.py`
- [Simulated phone and end-to-end audio bench](sage_bench/README.md) — `python -m sage_bench`
- Health and load: `/api/health`

As a dependency: `uv add "sage-realtime @ git+https://github.com/jscholz/sage-realtime@<commit>"`.

### Installation modes

The root `sage-realtime` wheel contains the runtime, server and benchmark code.
Only the standalone `sage-assist` wheel provides the `sage_assist` import.
In a checkout, `uv sync --extra assist` resolves it from the local subdirectory.
Use `--extra assist-whisper` for transcription or `--extra bench` for Assist
and SciPy. With pip, install both projects together for these extras, for
example `pip install ./sage_assist '.[assist-whisper]'`.

Client-only installations can use `pip install ./sage_assist` or keep a Git
pin ending in `@<commit>#subdirectory=sage_assist`. These need no server or Torch.

### Access codes

Set `token` in the service config to protect both WebSockets and
`POST /api/precision`. Use HTTPS and WSS. Pass `token=` to `SageClient`
(formerly `DuplexClient`), `Assist.connect` or `RealtimeLink.connect`.
These clients send `Authorization: Bearer <code>`.

For the demo, open `/#token=<percent-encoded-code>`. The fragment stays
in the browser. The page clears it from the address bar, uses a Bearer
header for precision changes and offers WebSocket protocols `sage.v1`
and `sage.auth.<base64url-encoded UTF-8 code>`. The server selects only
`sage.v1`. Treat the protocol header as sensitive. Legacy browsers can
fall back to `?token=<percent-encoded-code>`. Sage redacts token values in
its server logs, but proxies and browser history may retain query strings.

## Meeting controls (`/v1/realtime`)

These are for a client that sits the model in a meeting. Each is listed in
`session.created` under `session.sage.capabilities`.
- **Permission to speak:** `"sage": {"speak": "never" | "when_addressed" | "always", "names": [...]}`. When the model wanted to answer but may not, the client gets `sage.reply_held`. `response.create` lets it give one reply. Model-initiated hand-overs wait for permission too. A `sage.handover` covered by a [valid grant](docs/protocol/README.md#6-meeting-control-handshake-and-provenance-rev-21) can speak its result for 60 seconds after arrival. An ungranted result expires 20 seconds after arrival.
- **Earlier turns after a reconnect:** text items sent before the first audio. Up to 2,000 tokens are kept.
- **Clearing camera frames:** `sage.frames.clear`.
- **Idle warning:** `sage.idle_warning`, which `sage.keepalive` answers.

The full event list is in `sage_realtime/server/realtime.py`.

A [session profile](docs/protocol/README.md#session-profile) supplies the
assistant name, aliases, user and agent abilities. The hosted assist uses
these in prompts and takes wake names from the profile by default.
See [client hooks and WAV replay](sage_assist/README.md#profiles-and-hooks).

Wake names open a 20-second follow-up window after each addressed reply.
Set `session.sage.attention_s` or the profile’s `attention_s` to change it
(0 disables it). A supervisor must choose `answer` or `delegate` to grant a
nameless follow-up. If supervision is disabled or no decider is configured,
only questions and requests qualify until dismissal, quiet, mute or expiry.

**Speakerphone input.** Leave browser or OS echo cancellation enabled and
use the default `session.sage.input.echo="cancelled"`. For raw microphones,
install `pip install '.[aec]'` on the server, select **Raw mic (server cancels)**
in the demo or request `"raw"` before audio and send `sage.playback`.
See [Integrating a client: audio](docs/protocol/README.md#integrating-a-client-audio)
for the clocks, capabilities and fallback. This keeps voice interruption available.

To disable voice interruption, set `session.audio.input.turn_detection.interrupt_response`
to `false` to prevent microphone audio from cutting off replies. It defaults
to `true` and can change during playback. Switching to `never` or
`when_addressed` still stops the current reply. Switching to `always` releases
the current utterance’s waiting hand-over and drops older ones. See the [protocol](docs/protocol/README.md)
for cancellation controls and `sage.reply.done.cause`. Interrupted replies carry
`evidence` for the second that cut them off, including microphone levels before
and after echo cancellation. Enable units to see the same fields every second.

With hosted transcription, set `session.sage.speak` to `"when_addressed"`
and supply `session.sage.names` to override the configured list for this
session. The server echoes `"when_addressed"` in `session.updated`.
The hosted client checks the speech-to-text transcript for one of the names,
used as a form of address. The name has to open a sentence ("Robin, …",
"hey Robin, can you…"), be set off by commas inside one ("Before we move on,
Robin, add…"), or close one after a comma ("what do you think, Robin?").
Names match when split or misspelled ("Rob in", "Robbin", "Robinn"). The
speech-to-text is also told the names, so it spells them right, using a neutral
prompt. A prompt that addresses the name made it insert the name where nobody
said it.

Measured through the live speech path on synthetic meeting scenes (six voices;
33 addresses, 23 third-person mentions, 10 near-misses):

| Audio | Addresses caught | False wakes: mentions | False wakes: near-misses | Name heard where none was said |
|---|---|---|---|---|
| clean | 17/18 | 0/13 | 0/5 | 0 |
| room noise, 20 dB | 13/15 | 0/10 | 0/5 | 1 |

The misses are the speech-to-text dropping the name. Over 75 hours of real
meeting transcripts, the tested name never triggered a wake. Run it yourself with `bench/wake_eval.py`.

## Voices

`voices/default.safetensors` is made from the model family's own reference voice
(MiniCPM-o's `system_ref_audio.wav`, Apache-2.0). To add a voice from a clip of
someone who has agreed to it: `tools/make_voice_pack.py` (this one step uses the
original `stepaudio2` package for its speech tokenizer and speaker model; run it
offline, in a container without network).

## Logging

Off by default. With "Keep a log" on (page Settings) the server keeps audio,
camera frames and the transcript under `store` for `ttl_days` (7).

## Licence

Apache-2.0 (see [LICENSE](LICENSE) and [NOTICE.md](NOTICE.md)).
