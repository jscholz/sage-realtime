"""Production factories for the standalone service."""
import asyncio


async def sweep_sessions(store):
    while True:
        removed = await asyncio.to_thread(store.sweep)
        if removed:
            print(f"expired {len(removed)} recorded session(s)", flush=True)
        await asyncio.sleep(3600)


def load_runtime(cfg, device_index):
    import torch

    from ..engine import Runtime

    # Avoid CPU thread stalls on the small per-second spectrogram and VAD jobs.
    torch.set_num_threads(1)
    if device_index is not None:
        # The executor or batcher keeps this thread for all subsequent model work.
        torch.cuda.set_device(device_index)
    return Runtime.load(cfg.checkpoint, voice_wav=cfg.voice, vad_model=cfg.vad_model,
                        bits=cfg.bits, vision=cfg.vision, sound=cfg.sound, sound_cache=cfg.sound_cache)


def release_runtime():
    import torch

    torch.cuda.empty_cache()
