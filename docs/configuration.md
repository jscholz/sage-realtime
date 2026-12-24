# Server configuration

The service reads a JSON object at startup. [The configuration model](../sage_realtime/config.py)
defines the accepted keys. Errors identify the field, including nested paths such as
`assist.auditor.llm.model`. Use JSON numbers and booleans. The server validates the
file before applying `SAGE_BITS` and `SAGE_MAX_CONVERSATIONS`. Explicit paths take
precedence over paths derived from `weights`. Integer settings accept whole-valued
numbers such as `300.0`. A null `voices`, `assist.names` or `tail_min_remaining_s`
uses the default. Unknown top-level keys are errors. For this release, unknown
keys directly under `assist` produce a warning and are ignored.

- **Process** — `ProcessConfig` holds model paths, admission limits, storage, network
  settings and defaults. It supplies a separate `Policy` to each session.
- **Session** — `SessionConfig` resolves connection options and successful
  `session.update` requests. Query `assist=0|3|5` selects a bias preset.
  `barge=0` disables voice interruption even if the session requests it.
- **Hosted Assist** — `assist` configures the server's reference client.
  Omit it or use `null` or `{}` to disable hosted assistance.
  Supply `llm.base_url` and `llm.model`. Optional settings include credentials,
  `whisper`, `names`, `supervisor`, `fast_check`, `audit` (separate, merged or shadow),
  `auditor.llm`, `auditor.options`, `check_thinking`, `early_handoff` and
  `judged_address`. The request dictionaries in `supervisor`, `fast_check`,
  `auditor.options` and `llm.extra` pass provider fields through unchanged,
  including nested options such as `chat_template_kwargs`. Keep secrets in environment variables named by `api_key_env`.

## Startup silence

`prime_silence_units` is a nonnegative integer process setting. It defaults to
2. Set it to 0 to disable priming. Immediately before the first audio or live
text unit, both routes warm up the model with this many one-second blocks of
silence. The model is forced to listen. These internal steps run as fast as
inference allows and can add a one-time delay to the first input. They emit
no events and advance neither the input sequence nor the client sample clock.

## Echo guard and capture mode

The connection's **echo guard** suppresses quiet gated speech during playback
when there is no confirmed near-end speaker. Query `echo=0` disables that guard.
The session's **capture mode** `sage.input.echo` tells the server whether the
client already cancelled echo (`cancelled`, the default) or the server should
do so (`raw`). Set it [before the first audio](protocol/README.md). Either
capture mode works with either guard setting.

Each session uses one [input conditioner](../sage_realtime/conditioning.py)
once capture starts. Both routes track playback reports and fall back to
estimated playback. With the AEC extra, cancelled sessions run the same
canceller and double-talk detector in the background. Verification silences
a second before VAD only if the detector finds echo alone with a confident
delay, the estimated echo reaches the configured floor and the mic stays
within the allowed margin above it. Repeated loud, coherent echo switches
the session to raw processing and emits [`sage.input.echo_changed`](protocol/README.md#verifying-client-cancellation).
The process setting `echo_verify` defaults to `true`. Set it to `false` to
disable verification for all cancelled sessions. A client can opt out before
capture with `sage.input.echo_verify: false`. Raw input ignores this option.
If verification is disabled server-wide or AEC is unavailable, the server
omits the `echo_verify` capability. If construction fails, it also logs a
warning once for the session. In each case cancelled input passes through
unchanged and `session.updated` reports `echo_verify: false`.

Until the switch, speech still needs to meet the cancelled-mode barge RMS,
echo guard and onset thresholds. The detector can silence an entire second
of overlapping speech if it mistakes the mixture for echo. Run
`python bench/echo_verify.py` for a CPU replay at four residual gains.

The optional Realtime
cleaned stream uses the capture clock, including explicit gaps. Selecting
the linear stream leaves the model and hosted audio on the native path.

The engine and Dialogue share an [interruption policy](../sage_realtime/interruption.py).
It resolves deferred microphone evidence against playback before detection,
applies the echo guard and barge thresholds to detector output, then checks
queued audio after generation. A completed reply can still have a playing
tail. Its offset evidence follows the playback clock until a flush or a
new reply replaces it.

## Policy defaults and former locations

All rows are process settings unless a session override is listed. RMS values
are amplitudes relative to full scale. Durations use the units in the key,
except `result_playback_slack` which is in seconds.

| Former location | Keys and defaults | Purpose |
| --- | --- | --- |
| server/app.py and engine.py | `echo_guard_rms=.015`, `speaking_rms=.002` | Guard cutoff and speech floor after gating. Session can disable the guard. |
| engine.py | `barge_rms=.02`, `barge_probability=.9`, `barge_plain_ms=200` | Ordinary interruption without near-end evidence. |
| engine.py | `barge_near_rms=.025`, `barge_near_ms=96`, `barge_strong_probability=.98`, `barge_strong_ms=64` | Shorter onsets during double talk. |
| conditioning.py | `echo_verify_min_rms=.01` | Minimum estimated echo RMS at the mic for verification to silence a second or count it toward switching. |
| conditioning.py | `echo_verify_margin_db=6` | Maximum dB by which mic RMS can exceed estimated echo RMS for either action. Louder input passes through under the usual cancelled-mode rules. |
| conditioning.py | `echo_verify_hits=3`, `echo_verify_replies=2`, `echo_verify_window_s=15` | Require this many echo-only seconds across at least this many distinct replies in a rolling capture window. Only seconds with a confident delay estimate count. All three settings are positive integers. |
| conditioning.py | `echo_verify_rms=.015`, `echo_verify_coherence=.45` | Minimum mic RMS and coherence for an echo-only second to count toward switching. These thresholds do not control individual barge decisions. |
| echo.py | `aec_delay_ms=180`, `aec_search_rms=.006` | Initial cancellation delay and loudness floor for delay search. |
| echo.py | `near_quiet_rms=.01`, `near_quiet_clean_rms=.02`, `near_quiet_db=10` | Quiet render threshold and required residual level and margin during quiet playback. |
| echo.py | `near_low_coherence=.45`, `near_min_rms=.006`, `near_start_db=4` | Low-coherence cutoff, residual floor and margin after cancellation. |
| echo.py | `near_pass_ratio=.8`, `near_pass_rms=.04`, `near_pass_db=4`, `near_pass_trained_db=7` | Identify pass-through and test for a loud residual or excess over learned echo loss. |
| echo.py | `near_weak_raw_rms=.04`, `near_weak_peak=.07` | Loud microphone with weak echo correlation before training. |
| echo.py | `near_high_coherence=.70`, `near_max_coherence=.75`, `near_coherent_rms=.006`, `near_coherent_db=15` | Coherence range, residual floor and margin for highly coherent speech. |
| echo.py | `near_loud_rms=.04`, `near_cold_db=7` | Moderate coherence before training. |
| echo.py | `near_trained_rms=.006`, `near_min_db=10`, `near_clear_rms=.02`, `near_clear_db=7` | Moderate coherence after training, with separate level and margin pairs for faint and clear speech. |
| echo.py | `near_continuity_rms=.02`, `near_continuity_ratio=.5` | Absolute and relative floors for continuing speech. |
| echo.py | `near_prior_power=.25`, `near_unknown_power=.25`, `near_prediction_rms=.002`, `near_band_rms=.004` | Startup prediction, cap for unknown playback, prediction floor and band selection. |
| echo.py | `near_cold_train_coherence=.70`, `near_train_coherence=.80`, `near_train_rms=.002` | Initial and subsequent coherence thresholds and render floor for learning echo loss. |
| dialogue.py | `tail_closing_probability=.9`, `tail_overlap_probability=.98` | Speech probabilities for cutting the final generated audio and counting overlap with queued audio. |
| server/app.py and dialogue.py | `tail_interrupt_rms=.01`, `tail_min_remaining_s=0`, `tail_min_clean=.02`, `tail_queued_s=.05` | Tail cut level, playback saved, cleaned level and estimated queue floor. |
| dialogue.py | `tail_overlap_ms=400`, `tail_overlap_rms=.08` | Count sustained double talk overlapping a reported tail. |
| dialogue.py | `playback_grace_s=.5`, `playback_lead_s=.2`, `result_playback_slack=.5` | Estimated playback end, initial buffering and result release. |
| dialogue.py and server/app.py | `grant_ttl_s=8`, `held_ttl_s=20`, `wanted_ttl_s=12` | Unused grant, held offer and handover lifetimes. A handover may specify `ttl_ms`. |
| dialogue.py and server/app.py | `max_pending_requests=4`, `call_timeout_s=120`, `result_authorization_s=60`, `correction_grant_s=60` | Pending calls, call deadline, authorized results and corrections. |
| dialogue.py and server/app.py | `queue_limit=16`, `history_limit=500` | Queued work and remembered turn or command entries. Outstanding commands remain addressable. |
| server/app.py | `assist_bias=3`, `assist_units=3`, `assist_after=1`, `assist_min_speech_ms=300` | Turn-taking bias, duration, onset and minimum speech. Session preset overrides bias. Direct engine calls retain zero bias and zero minimum speech. |
| Hosted client defaults in sage_assist/assist.py | `assist.attention_s=20`, `assist.plain_grant_delay_s=1` | Follow-up attention and wait before a plain grant. Session `attention_s` takes precedence over profile attention, then the hosted default. |
