# Sage Realtime. Weights are NOT in the image: mount the weights folder
# (tools/setup_weights.py) read-only at /weights. Only the NVIDIA driver is
# needed on the host (CUDA comes from the torch wheels).
FROM python:3.12.12-slim
COPY --from=ghcr.io/astral-sh/uv:0.8.15 /uv /usr/local/bin/uv
# A C compiler: Triton builds the 8-bit kernels' launcher on first use ("bits": 8).
RUN apt-get update && apt-get install -y --no-install-recommends gcc libc6-dev && rm -rf /var/lib/apt/lists/*
WORKDIR /app
ENV UV_LINK_MODE=copy UV_COMPILE_BYTECODE=1 PYTHONUNBUFFERED=1 HOME=/tmp
# Less fragmentation: several conversations allocate and free caches of different sizes.
ENV PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
COPY pyproject.toml uv.lock ./
COPY --chmod=a+rX sage_protocol ./sage_protocol
COPY --chmod=a+rX sage_assist ./sage_assist
RUN uv sync --frozen --extra assist-whisper --no-install-project --no-dev
COPY --chmod=a+rX sage_realtime ./sage_realtime
COPY --chmod=a+rX tools ./tools
COPY --chmod=a+rx entrypoint.sh service.docker.json ./
ENV PATH=/app/.venv/bin:$PATH
RUN mkdir /logs && chown 1000:1000 /logs
USER 1000:1000
EXPOSE 18080
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s \
  CMD python -c "import json,sys,urllib.request as u; sys.exit(0 if json.load(u.urlopen('http://127.0.0.1:18080/api/health', timeout=4))['ready'] else 1)"
ENTRYPOINT ["/app/entrypoint.sh"]
