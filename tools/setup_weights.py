#!/usr/bin/env python3
"""Fetch and prepare everything the service needs, from public sources.

  python tools/setup_weights.py --out weights [--ears]

Makes:
  weights/checkpoint/   Sage-Interaction from Hugging Face (internlm/Sage-Interaction,
                        pinned revision): config, tokenizer, the four safetensors shards
  weights/sound/        flow.safetensors + hift.safetensors, converted from the
                        checkpoint's assets/token2wav/{flow,hift}.pt. The .pt files are
                        torch pickles; they are opened with weights_only=True, which
                        refuses anything but tensors (no code runs).
  weights/voices/       the default voice pack shipped in this repository
  weights/vad/          Silero VAD v6 (onnx, MIT), checked against a known hash
  weights/ears/         (--ears) Whisper large-v3-turbo for CTranslate2 (MIT), for the
                        listener transcript and the supervisor

About 19 GB. Needs: huggingface_hub (and faster-whisper for --ears).
"""
import argparse
import hashlib
import shutil
import urllib.request
from pathlib import Path

REPO = "internlm/Sage-Interaction"
REVISION = "f9c82a44ed3ed773daf2bfe042eac320029649ed"
VAD_URL = "https://github.com/snakers4/silero-vad/raw/v6.2.3/src/silero_vad/data/silero_vad.onnx"
VAD_SHA256 = "1a153a22f4509e292a94e67d6f9b85e8deb25b4988682b7e174c65279d8788e3"
HERE = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def checkpoint(out: Path) -> None:
    from huggingface_hub import snapshot_download

    hf = out / "hf"
    snapshot_download(REPO, revision=REVISION, local_dir=hf, allow_patterns=[
        "config.json", "model.safetensors.index.json", "model-*.safetensors", "tokenizer.json", "README.md", "LICENSE*",
        "assets/token2wav/flow.pt", "assets/token2wav/hift.pt"])
    ck = out / "checkpoint"
    ck.mkdir(parents=True, exist_ok=True)
    for f in hf.iterdir():
        if f.is_file():
            target = ck / f.name
            if not target.exists():
                target.symlink_to(f.resolve())
    sound(hf / "assets/token2wav", out / "sound")


def sound(src: Path, dst: Path) -> None:
    import torch
    from safetensors.torch import save_file

    dst.mkdir(parents=True, exist_ok=True)
    for name in ("flow", "hift"):
        target = dst / f"{name}.safetensors"
        if target.exists():
            continue
        state = torch.load(src / f"{name}.pt", map_location="cpu", weights_only=True)
        tensors = {k: v.contiguous() for k, v in state.items() if isinstance(v, torch.Tensor)}
        save_file(tensors, str(target), metadata={"source": f"{name}.pt", "source_sha256": sha256(src / f"{name}.pt")})
        print("converted", target)


def vad(out: Path) -> None:
    target = out / "vad/silero_vad.onnx"
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        urllib.request.urlretrieve(VAD_URL, target)
    if sha256(target) != VAD_SHA256:
        raise SystemExit(f"{target}: unexpected checksum (remove it and try again)")


def ears(out: Path) -> None:
    from faster_whisper import download_model

    download_model("large-v3-turbo", output_dir=str(out / "ears/whisper-large-v3-turbo-ct2"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="weights")
    ap.add_argument("--ears", action="store_true", help="also fetch the speech-to-text model")
    args = ap.parse_args()
    out = Path(args.out).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    checkpoint(out)
    voices = out / "voices"
    voices.mkdir(exist_ok=True)
    for pack in (HERE / "voices").glob("*.safetensors"):
        shutil.copy2(pack, voices / pack.name)
    vad(out)
    if args.ears:
        ears(out)
    print(f"ready: {out}  (use \"weights\": \"{out}\" in the service config)")


if __name__ == "__main__":
    main()
