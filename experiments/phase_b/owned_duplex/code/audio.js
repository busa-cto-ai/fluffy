class DuplexAudio extends AudioWorkletProcessor {
  constructor() {
    super();
    this.input = new Int16Array(960);
    this.write = 0;
    this.queue = [];
    this.read = 0;
    this.epoch = 0;
    this.port.onmessage = ({data}) => {
      if (data.epoch !== this.epoch || this.queue.length >= 3) {
        this.queue = [];
        this.read = 0;
      }
      this.epoch = data.epoch;
      this.queue.push(data.pcm);
    };
  }

  process(inputs, outputs) {
    const mic = inputs[0][0];
    const speaker = outputs[0][0];
    for (let i = 0; i < speaker.length; i++) {
      if (this.queue.length) {
        speaker[i] = this.queue[0][this.read++] / 32768;
        if (this.read === this.queue[0].length) {
          this.queue.shift();
          this.read = 0;
        }
      }
      this.input[this.write++] = Math.max(-32768, Math.min(32767, Math.round((mic?.[i] || 0) * 32768)));
      if (this.write === this.input.length) {
        this.port.postMessage(this.input.buffer, [this.input.buffer]);
        this.input = new Int16Array(960);
        this.write = 0;
      }
    }
    return true;
  }
}
registerProcessor("duplex-audio", DuplexAudio);
