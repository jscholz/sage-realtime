#!/usr/bin/env python3
"""Turn a reference clip into a voice pack for sage_realtime.sound (run ONCE per
voice, offline, in the no-network sandbox: it uses the ORIGINAL speech
tokenizer and speaker model through stepaudio2, exactly as the original
prepares a voice).

  make_voice_pack.py --token2wav <checkpoint>/assets/token2wav --wav voice.wav --out voice.safetensors

The pack holds: prompt_tokens [1, n] (int32), speaker [1, 192], prompt_mel [1, 2n, 80].
"""
import argparse
import contextlib
import io
import json
from hashlib import sha256
from pathlib import Path

import torch
from safetensors.torch import save_file


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--token2wav", required=True)
    ap.add_argument("--wav", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    from stepaudio2 import Token2wav            # original code: sandbox only

    t2w = Token2wav(args.token2wav, float16=False)
    with contextlib.redirect_stdout(io.StringIO()):
        tokens, _, speaker, mel, _ = t2w._prepare_prompt(args.wav)
    tensors = dict(prompt_tokens=tokens.to(torch.int32).cpu().contiguous(), speaker=speaker.float().cpu().contiguous(),
                   prompt_mel=mel.float().cpu().contiguous())
    wav = Path(args.wav)
    source = f"{wav.name}, sha256:{sha256(wav.read_bytes()).hexdigest()}"
    save_file(tensors, args.out, metadata=dict(source=source, made_with="stepaudio2 Token2wav._prepare_prompt"))
    print(json.dumps({k: list(v.shape) for k, v in tensors.items()}))


if __name__ == "__main__":
    main()
