# Notices

Sage Realtime is an independent re-implementation; it contains no code copied
from the projects below except where stated, but it follows their published
code closely and depends on their model weights.

- Sage-Interaction (InternLM), Apache-2.0 — https://github.com/InternLM/Sage-Interaction,
  https://huggingface.co/internlm/Sage-Interaction. `sage_realtime/prompts/frontend.txt`
  is the system prompt the model was released with, unchanged.
- MiniCPM-o 4.5 (OpenBMB), Apache-2.0 — the base model and its code.
  `voices/default.safetensors` is derived from MiniCPM-o's `assets/system_ref_audio.wav`.
- CosyVoice 2 (FunAudioLLM), Apache-2.0, as packaged in stepaudio2 for MiniCPM-o —
  architecture of the token-to-waveform stage (flow matching + HiFT vocoder).
- Silero VAD (snakers4), MIT — speech detector, fetched by tools/setup_weights.py.
- Whisper large-v3-turbo (OpenAI), MIT, via faster-whisper (SYSTRAN), MIT — optional
  listener transcript.
