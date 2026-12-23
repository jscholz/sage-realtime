#!/usr/bin/env bash
# bench/ab_run.sh <label> [run_suite.py flags, e.g. --bits 8]
# Free the selected GPU before running. If a service needs pausing, stop it
# manually and restore its previous state after the run.
# Optional SAGE_MOUNT exposes a directory for weight symlinks (read-only).
# SAGE_VOICE is relative to SAGE_WEIGHTS, SAGE_BASELINE to SAGE_RESULTS.
set -euo pipefail
label=${1:?provide a run label}
shift
repo=$(cd "$(dirname "$0")/.." && pwd)
cases=${SAGE_CASES:?absolute cases directory}
weights=${SAGE_WEIGHTS:?absolute weights directory}
results=${SAGE_RESULTS:?absolute results directory}
gpu=${SAGE_GPU:?GPU index}
image=${SAGE_IMAGE:?container image}
voice=${SAGE_VOICE:-voices/default.safetensors}
name=$(date +%Y%m%d-%H%M%S)-$(git -C "$repo" rev-parse --short HEAD)-$label
run=$results/$name
mkdir -p "$run"
extra=()
[ -n "${SAGE_MOUNT:-}" ] && extra=(-v "$SAGE_MOUNT:$SAGE_MOUNT:ro")
in_container() {
  docker run --rm --device "nvidia.com/gpu=$gpu" --user "$(id -u):$(id -g)" -e HOME=/tmp --tmpfs /tmp:exec,size=8g --shm-size 2g \
    -v "$repo:/src:ro" -v "$cases:/cases:ro" -v "$weights:/weights:ro" -v "$results:/results" "${extra[@]}" \
    --entrypoint "" -w /src "$image" "$@"
}
echo "== replaying ($label: $*)"
in_container env RUN="/results/$name" VOICE="/weights/$voice" sh -c 'nv=$(python -c "import nvidia, os; print(os.path.dirname(nvidia.__path__[0]))"); export LD_LIBRARY_PATH=$nv/nvidia/cublas/lib:$nv/nvidia/cudnn/lib:$nv/nvidia/cuda_runtime/lib:$nv/nvidia/cuda_nvrtc/lib
  python suite/run_suite.py --cases /cases --out "$RUN" --checkpoint /weights/checkpoint \
    --voice "$VOICE" --vad /weights/vad/silero_vad.onnx "$@" > "$RUN/suite.log" 2>&1 &&
  python tools/ears/transcribe.py --model /weights/ears/whisper-large-v3-turbo-ct2 "$RUN"/*/output.wav > "$RUN/transcripts.txt" 2>&1' sh "$@"
score_args=()
if [[ -n ${SAGE_SET_BASELINE:-} ]]; then
  score_args+=(--set-baseline --baseline "/results/${SAGE_BASELINE:?provide a baseline filename}")
elif [[ -n ${SAGE_BASELINE:-} ]]; then
  score_args+=(--baseline "/results/$SAGE_BASELINE")
fi
docker run --rm --user "$(id -u):$(id -g)" -v "$repo:/src:ro" -v "$cases:/cases:ro" -v "$results:/results" --entrypoint "" -w /src "$image" \
  python suite/score.py --cases /cases --run "/results/$name" "${score_args[@]}" | tee "$run/scores.txt"
echo "run: $run"
