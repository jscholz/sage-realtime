# Cleaned microphone replay

Use `cleaned_audio: true` (equivalent to `"linear"`) for client transcription.
This choice preserves more near-end speech and reduces median echo in this
replay. Some echo remains, particularly during acquisition and overlap.
The model, detector and hosted transcription retain AEC3. This replay
doesn't measure their decisions or transcription accuracy.

## Measurements

40 recordings across two transports, 246 USER and 676 ECHO word spans.
Values are cleaned/raw dB. Higher values predict USER for ROC AUC.

| Output | Label | Min | P10 | Median | P90 | Max | AUC across labels |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Recorded AEC3 | USER | -40.65 | -4.43 | -0.64 | -0.25 | 0.22 | 0.9307 |
| Recorded AEC3 | ECHO | -62.30 | -39.56 | -11.32 | -3.07 | -0.25 | |
| Linear | USER | -5.53 | -0.23 | -0.02 | 0.00 | 0.00 | 0.9788 |
| Linear | ECHO | -39.98 | -24.96 | -15.60 | -2.65 | 0.00 | |

Full-record cross-correlation with raw capture peaked at **zero samples
on all 40 linear replays**, with identical sample counts. Recorded AEC3
lagged by 213–222 samples. One transport's recordings were 224 samples
short. A separate broadband test measured 224 samples of native processing
delay at 24 kHz. The explicit AEC3 mode now compensates that delay and
drains the tail on orderly close. Frequency-dependent filtering can still
move the speech correlation peak by several samples.

The incremental linear stage averaged **1.22% of one core**, with a maximum
run average of 2.61%. This is thread CPU time over audio duration with
20 ms appends, including GCC search, filter updates and PCM conversion.
It excludes disk I/O, scoring, transport and the existing model AEC3 path.
A separate in-memory check fed the same 40 references in 20 ms blocks
through the Realtime cancellation handler, including native AEC3 and
base64 encoding and decoding. The combined path averaged 2.00% of one
core excluding network and model work. Every emitted range was contiguous
and the assembled PCM matched the microphone length with zero peak lag.
Cost varies with render activity, hardware and append size.

The synthetic speech test with a direct path and reflection measured
20.6 dB ERLE after convergence and −0.12 dB gain on the independent near
voice during overlap. The broadband test with a diffuse tail measured
40.5 dB ERLE and −0.01 dB near gain.

## Reproduction

Run in an environment with the bench dependencies installed.

```sh
python bench/linear_echo.py --labels words.csv DUMP_ROOT
python tests/test_linear_echo.py
```

Supply one or more directories containing or enclosing runs arranged as
`TRANSPORT/vNN/RUN/`. Each run needs 24 kHz mono PCM16 files
`mic-as-sent.wav`, `reference.wav` and `stt-input.wav`. The reference
already includes send-time placement and silence. It approximates the
server render clock and can differ from actual playout. Replay processes it
causally without fitting to labels or using a separately recorded speaker
track. The script writes no files.

Use the raw-word label CSV from the offline alignment study. The required
columns are `run` (transport initial followed by NN), `start` and `end`
(seconds), and `user` (True or False). Add `--words` for each span's
sample bounds, label, recorded score and linear score. USER denotes an
ordered match to the normalized script within its time window with 0.5 s
tolerance. Unmatched words count as ECHO and can include recognition
errors. Spans may contain both voices. These runs informed filter tuning,
so results describe this corpus.

The score is the difference of unpadded word RMS levels with a −120 dBFS
floor. The recorded baseline uses the study's 220-sample advance and all
scores use common support. Linear audio is unshifted. Rank-based AUC gives
half credit for ties.
