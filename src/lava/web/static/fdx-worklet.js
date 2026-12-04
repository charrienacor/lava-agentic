/* The FDX capture worklet — the mic side of the voice pipeline.
 *
 * Runs on the audio thread: no allocation in the loop, no console, no
 * WebSocket. It converts 128-sample Float32 blocks into 16 kHz mono
 * Int16 PCM, posting exactly FRAME_MS of audio per message (the
 * server's serializer expects whole frames; torn frames are dropped).
 *
 * class FDxCaptureProcessor extends AudioWorkletProcessor — the
 * registerProcessor call is what the main thread's addModule loads.
 */
class FDxCaptureProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this._buf = new Int16Array(0);
    this._need = 320;        // 16 kHz × 20 ms = 320 samples per message
    this._acc = [];          // pending Int16 samples before posting
  }

  process(inputs) {
    const ch = inputs[0] && inputs[0][0];
    if (!ch) return true;                    // no mic yet: keep running

    // Float32 [-1, 1] → Int16 with clamp
    for (let i = 0; i < ch.length; i++) {
      let s = ch[i];
      if (s > 1) s = 1; else if (s < -1) s = -1;
      this._acc.push(s < 0 ? s * 0x8000 : s * 0x7fff);
    }
    // post whole FRAME_MS chunks only
    while (this._acc.length >= this._need) {
      const frame = new Int16Array(this._need);
      for (let i = 0; i < this._need; i++) frame[i] = this._acc[i];
      this._acc = this._acc.slice(this._need);
      this.port.postMessage(frame.buffer, [frame.buffer]);
    }
    return true;
  }
}

registerProcessor("fdx-capture", FDxCaptureProcessor);
