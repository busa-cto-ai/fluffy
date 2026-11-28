class CallerCapture extends AudioWorkletProcessor {
  constructor() {
    super();
    this.block = new Int16Array(2048);
    this.size = 0;
    this.done = false;
    this.port.onmessage = ({data}) => {
      if (data === 'stop' && !this.done) {
        this.done = true;
        if (this.size) this.port.postMessage(this.block.slice(0, this.size));
        this.port.postMessage('stopped');
      }
    };
  }
  process(inputs) {
    if (this.done) return false;
    const channel = inputs[0][0];
    if (channel) {
      for (const sample of channel) {
        this.block[this.size++] = Math.max(-32768, Math.min(32767, Math.round(sample * 32768)));
        if (this.size === this.block.length) {
          this.port.postMessage(this.block, [this.block.buffer]);
          this.block = new Int16Array(2048);
          this.size = 0;
        }
      }
    }
    return true;
  }
}
registerProcessor('caller-capture', CallerCapture);
