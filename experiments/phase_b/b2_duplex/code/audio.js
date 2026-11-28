// Schedule every returned frame in capture-clock samples. Missing its slot is counted.
class Duplex extends AudioWorkletProcessor {
  constructor(options) {
    super();
    this.size = options.processorOptions.frame;
    this.delay = options.processorOptions.delay;
    this.seq = this.write = this.epoch = this.misses = this.missing = this.late = 0;
    this.fadeLength = Math.round(sampleRate * 0.004);
    this.fadeLeft = 0;
    this.queue = new Map();
    this.mic = new Int16Array(this.size);
    this.played = new Int16Array(this.size);
    this.port.onmessage = ({data}) => {
      if (data.epoch > this.epoch) {
        this.fadeLeft = this.fadeLength;
        this.epoch = data.epoch;
        // Drain at most four milliseconds of obsolete audio at decreasing gain.
      }
      if (data.invalidate) return;
      const slot = data.seq + this.delay;
      if (slot < this.seq || (slot === this.seq && this.write)) this.late++;
      else this.queue.set(slot, data);
    };
  }
  process(inputs,outputs) {
    const mic = inputs[0][0], sink = outputs[0][0];
    if (this.origin === undefined) this.origin = currentFrame;
    for (let i=0;i<sink.length;i++) {
      if (!this.write) {
        this.clock = currentFrame+i-this.origin;
        this.slot = this.queue.get(this.seq);
        this.queue.delete(this.seq);
        if (!this.slot && this.seq >= this.delay) this.misses++;
      }
      const gain = this.slot?.epoch === this.epoch ? 1 : this.fadeLeft / this.fadeLength;
      const x = Math.round((this.slot?.pcm[this.write] || 0) * gain);
      if (this.fadeLeft) this.fadeLeft--;
      sink[i] = x/32768;
      this.played[this.write] = x;
      if (!mic) this.missing++;
      this.mic[this.write++] = Math.max(-32768,Math.min(32767,Math.round((mic?.[i] || 0)*32768)));
      if (this.write === this.size) {
        const buffer = new ArrayBuffer(24+this.size*4);
        new Uint32Array(buffer,0,6).set([this.seq,this.clock,this.slot?.epoch || 0,this.misses,this.missing,this.late]);
        new Int16Array(buffer,24,this.size).set(this.mic);
        new Int16Array(buffer,24+2*this.size,this.size).set(this.played);
        this.port.postMessage(buffer,[buffer]);
        this.seq++;
        this.write = 0;
      }
    }
    return true;
  }
}
registerProcessor("b2-duplex",Duplex);
