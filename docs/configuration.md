# Server configuration

The service reads a JSON object at startup. [The configuration model](../sage_realtime/config.py)
defines the accepted keys. Errors identify the field, including nested paths such as
`assist.auditor.llm.model`. Use JSON numbers and booleans. The server validates the
file before applying `SAGE_BITS` and `SAGE_MAX_CONVERSATIONS`. Explicit paths take
precedence over paths derived from `weights`.

- **Process** — `ProcessConfig` holds model paths, admission limits, storage, network
  settings and defaults. It supplies a separate `Policy` to each session.
- **Session** — `SessionConfig` resolves connection options and successful
  `session.update` requests. Query `assist=0|3|5` selects a bias preset.
  `barge=0` disables voice interruption even if the session requests it.
- **Hosted Assist** — `assist` configures the server's reference client.
  Supply `llm.base_url` and `llm.model`. Optional settings include credentials,
  `whisper`, `names`, `supervisor`, `fast_check`, `audit` (separate, merged or shadow),
  `auditor.llm`, `auditor.options`, `check_thinking`, `early_handoff` and
  `judged_address`. The provider request payload in `llm.extra` accepts arbitrary
  JSON fields. Keep secrets in environment variables named by `api_key_env`.

## Echo guard and capture mode

The connection's **echo guard** suppresses quiet gated speech during playback
when there is no confirmed near-end speaker. Query `echo=0` disables that guard.
The session's **capture mode** `sage.input.echo` tells the server whether the
client already cancelled echo (`cancelled`, the default) or the server should
do so (`raw`). Set it [before the first audio](protocol/README.md). Either
capture mode works with either guard setting.

## Policy defaults and former locations

All rows are process settings unless a session override is listed. RMS values
are amplitudes relative to full scale. Durations use the units in the key,
except `result_playback_slack` which is in seconds.

| Former location | Keys and defaults | Purpose |
| --- | --- | --- |
| server/app.py and engine.py | `echo_guard_rms=.015`, `speaking_rms=.002` | Guard cutoff and speech floor after gating. Session can disable the guard. |
| engine.py and dialogue.py | `barge_rms=.02`, `barge_probability=.9`, `barge_plain_ms=200` | Ordinary interruption without near-end evidence. Probability also gates a closing tail cut. |
| engine.py and dialogue.py | `barge_near_rms=.025`, `barge_near_ms=96`, `barge_strong_probability=.98`, `barge_strong_ms=64` | Shorter onsets during double talk. Strong probability also gates tail overlap. |
| echo.py and server/app.py | `aec_delay_ms=180`, `near_quiet_rms=.01` | Initial cancellation delay and quiet render threshold. |
| echo.py | `near_min_rms=.006`, `near_clear_rms=.02`, `near_loud_rms=.04` | Residual floors for near-end speech. |
| echo.py | `near_start_db=4`, `near_clear_db=7`, `near_min_db=10`, `near_coherent_db=15` | Required excess over predicted echo for startup, clear, faint and coherent speech. |
| echo.py | `near_low_coherence=.45`, `near_high_coherence=.70`, `near_max_coherence=.75`, `near_train_coherence=.80` | Choose detection rules and when to learn echo loss. |
| echo.py | `near_pass_ratio=.8`, `near_weak_peak=.07`, `near_continuity_ratio=.5` | Identify pass-through, weak echo and continuing speech. |
| echo.py | `near_prior_power=.25`, `near_prediction_rms=.002`, `near_band_rms=.004` | Startup power estimate, prediction floor and band selection. |
| server/app.py and dialogue.py | `tail_interrupt_rms=.01`, `tail_min_remaining_s=0`, `tail_min_clean=.02`, `tail_queued_s=.05` | Tail cut level, playback saved, cleaned level and estimated queue floor. |
| dialogue.py | `tail_overlap_ms=400`, `tail_overlap_rms=.08` | Count sustained double talk overlapping a reported tail. |
| dialogue.py | `playback_grace_s=.5`, `playback_lead_s=.2`, `result_playback_slack=.5` | Estimated playback end, initial buffering and result release. |
| dialogue.py and server/app.py | `grant_ttl_s=8`, `held_ttl_s=20`, `wanted_ttl_s=12` | Unused grant, held offer and handover lifetimes. A handover may specify `ttl_ms`. |
| dialogue.py and server/app.py | `max_pending_requests=4`, `call_timeout_s=120`, `result_authorization_s=60`, `correction_grant_s=60` | Pending calls, call deadline, authorized results and corrections. |
| dialogue.py and server/app.py | `queue_limit=16`, `history_limit=500` | Queued work and remembered turn or command entries. Outstanding commands remain addressable. |
| server/app.py | `assist_bias=3`, `assist_units=3`, `assist_after=1`, `assist_min_speech_ms=300` | Turn-taking bias, duration, onset and minimum speech. Session preset overrides bias. Direct engine calls retain zero bias and zero minimum speech. |
| Hosted client defaults in sage_assist/assist.py | `assist.attention_s=20`, `assist.plain_grant_delay_s=1` | Follow-up attention and wait before a plain grant. Session `attention_s` takes precedence over profile attention, then the hosted default. |
