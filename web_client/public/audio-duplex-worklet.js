/**
 * Full-Duplex Web Audio Worklet Processors:
 *  1) duplex-capture-processor: Buffers 16kHz mic audio into 320-sample (20ms) PCM frames
 *     WITHOUT forwarding mic samples to speaker output (no local feedback loop).
 *  2) duplex-playback-processor: Circular PCM playback buffer supporting O(1) instant flush
 *     on BARGE_IN_FLUSH and periodic played_ms acknowledgment callbacks.
 */

class DuplexCaptureProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this._frameSamples = 320;
    this._buffer = new Float32Array(this._frameSamples);
    this._offset = 0;
  }

  process(inputs) {
    const input = inputs[0];
    if (!input || !input[0]) {
      return true;
    }
    const channel = input[0];
    let idx = 0;
    while (idx < channel.length) {
      const space = this._frameSamples - this._offset;
      const copyCount = Math.min(space, channel.length - idx);
      this._buffer.set(channel.subarray(idx, idx + copyCount), this._offset);
      this._offset += copyCount;
      idx += copyCount;

      if (this._offset >= this._frameSamples) {
        const int16 = new Int16Array(this._frameSamples);
        let sumSq = 0;
        for (let i = 0; i < this._frameSamples; i += 1) {
          const s = Math.max(-1, Math.min(1, this._buffer[i]));
          sumSq += s * s;
          int16[i] = s < 0 ? s * 32768 : s * 32767;
        }
        const rms = Math.sqrt(sumSq / this._frameSamples);
        this.port.postMessage(
          { type: 'capture_frame', pcmBuffer: int16.buffer, rms },
          [int16.buffer]
        );
        this._offset = 0;
      }
    }
    // Intentionally leave outputs silent to sever mic-to-speaker echo loop
    return true;
  }
}

class DuplexPlaybackProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this._capacity = 24000 * 45; // 45s circular float buffer at 24kHz so fast clause bursts never clip
    this._ring = new Float32Array(this._capacity);
    this._readIdx = 0;
    this._writeIdx = 0;
    this._available = 0;
    this._epoch = 0;
    this._turnId = '';
    this._playedSamplesInTurn = 0;
    this._ackAccumulator = 0;

    this.port.onmessage = (ev) => {
      const msg = ev.data;
      if (!msg) return;

      if (msg.type === 'flush') {
        // Immediate O(1) drop on HARD_BARGE_IN
        this._readIdx = this._writeIdx;
        this._available = 0;
        this._turnId = '';
        this._playedSamplesInTurn = 0;
        this._ackAccumulator = 0;
        this._epoch = typeof msg.newEpoch === 'number' ? msg.newEpoch : this._epoch + 1;
        this.port.postMessage({ type: 'flushed', epoch: this._epoch });
        return;
      }

      if (msg.type === 'chunk') {
        if (typeof msg.epoch === 'number' && msg.epoch < this._epoch) {
          return;
        }
        if (typeof msg.epoch === 'number' && msg.epoch > this._epoch) {
          this._epoch = msg.epoch;
          this._turnId = typeof msg.turnId === 'string' ? msg.turnId : this._turnId;
          this._readIdx = this._writeIdx;
          this._available = 0;
          this._playedSamplesInTurn = 0;
          this._ackAccumulator = 0;
        } else if (!this._turnId && typeof msg.turnId === 'string') {
          this._turnId = msg.turnId;
        }
        const pcmInt16 = new Int16Array(msg.pcmBuffer);
        for (let i = 0; i < pcmInt16.length; i += 1) {
          if (this._available >= this._capacity) {
            break;
          }
          this._ring[this._writeIdx] = pcmInt16[i] / 32768.0;
          this._writeIdx = (this._writeIdx + 1) % this._capacity;
          this._available += 1;
        }
      }
    };
  }

  process(_inputs, outputs) {
    const output = outputs[0];
    if (!output || !output[0]) {
      return true;
    }
    const ch = output[0];
    let playedNow = 0;
    for (let i = 0; i < ch.length; i += 1) {
      if (this._available > 0) {
        ch[i] = this._ring[this._readIdx];
        this._readIdx = (this._readIdx + 1) % this._capacity;
        this._available -= 1;
        playedNow += 1;
      } else {
        ch[i] = 0;
      }
    }
    if (playedNow > 0) {
      this._playedSamplesInTurn += playedNow;
      this._ackAccumulator += playedNow;
      // Report client playback ACK roughly every 60ms (1440 samples @ 24kHz)
      if (this._ackAccumulator >= 1440) {
        this._ackAccumulator = 0;
        const playedMs = (this._playedSamplesInTurn / sampleRate) * 1000.0;
        this.port.postMessage({ type: 'playback_ack', playedMs, turnId: this._turnId });
      }
    }
    return true;
  }
}

registerProcessor('duplex-capture-processor', DuplexCaptureProcessor);
registerProcessor('duplex-playback-processor', DuplexPlaybackProcessor);
