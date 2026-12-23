#!/bin/sh
set -e
config=${SAGE_CONFIG:-${DUPLEX_VOICE_CONFIG:-/app/service.docker.json}}
nv=$(python -c "import nvidia, os; print(os.path.dirname(nvidia.__path__[0]))" 2>/dev/null || true)
if [ -n "$nv" ]; then
  export LD_LIBRARY_PATH="$nv/nvidia/cublas/lib:$nv/nvidia/cudnn/lib:$nv/nvidia/cuda_runtime/lib:$nv/nvidia/cuda_nvrtc/lib:${LD_LIBRARY_PATH:-}"
fi
exec python -m sage_realtime.server --config "$config" "$@"
