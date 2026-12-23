# Evaluation suite

Replays conversations through the runtime exactly (same audio, same camera
frames, same random seeds), then scores them against what was expected.

A case is a folder: `case.json` (what was said when, and what should happen:
`reply`, `none`, `delegate`), `input.wav` (16 kHz, the listener's side) and
optionally `frames/NNNNNN.jpg` (camera, one per second).

    # make a case from a logged session (Settings › Keep a log)
    uv run python suite/make_case.py --session runs/sessions/<id> --name my-case
    # optional: record what the supervisor would decide for each utterance
    uv run python suite/label_routes.py my-case --base-url http://127.0.0.1:8000/v1
    # replay every case and score
    uv run python suite/run_suite.py --cases suite/cases --out results/run1 \
        --checkpoint weights/checkpoint --voice weights/voices/default.safetensors --vad weights/vad/silero_vad.onnx
    uv run python suite/score.py --cases suite/cases --run results/run1

Measures: questions answered and reply delay, hand-overs, clipped endings and
lost words (needs the speech-to-text model: `tools/ears/transcribe.py` on each
`output.wav` first), babble after a reply, playback gaps, talking over the
listener, cut-offs, worst compute per second, memory.
