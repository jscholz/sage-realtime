// Runs on the audio thread: collects the microphone signal and hands the page
// exactly one second at a time, resampled to 16 kHz mono.
class Capture extends AudioWorkletProcessor {
  constructor() { super(); this.buffer = new Float32Array(sampleRate); this.filled = 0; }
  process(inputs) {
    const input = inputs[0] && inputs[0][0];
    if (!input) return true;
    let offset = 0;
    while (offset < input.length) {
      const n = Math.min(input.length - offset, this.buffer.length - this.filled);
      this.buffer.set(input.subarray(offset, offset + n), this.filled);
      const previous = this.filled;
      this.filled += n; offset += n;
      if (Math.floor(4 * previous / sampleRate) !== Math.floor(4 * this.filled / sampleRate)) {
        this.port.postMessage(Math.round(this.filled * 16000 / sampleRate));
      }
      if (this.filled === this.buffer.length) {
        const out = new Float32Array(16000), ratio = this.buffer.length / 16000;
        for (let i = 0; i < 16000; i++) {            // average the source samples that fall in each output sample
          const a = Math.floor(i * ratio), b = Math.max(a + 1, Math.floor((i + 1) * ratio));
          let sum = 0; for (let j = a; j < b; j++) sum += this.buffer[j];
          out[i] = sum / (b - a);
        }
        this.port.postMessage(out, [out.buffer]);
        this.filled = 0;
      }
    }
    return true;
  }
}
registerProcessor('capture', Capture);
