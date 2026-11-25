// Exercise the browser worklet's capture clock, stale-frame fade and missed-slot accounting.
const {readFileSync}=require("node:fs");
const path=require("node:path"),vm=require("node:vm"),assert=require("node:assert/strict");
let Worklet;
const captured=[];
const context={
  AudioWorkletProcessor:class {constructor(){this.port={postMessage:buf=>captured.push(buf)};}},
  sampleRate:24000,currentFrame:0,
  registerProcessor:(_,ctor)=>{Worklet=ctor;}
};
vm.runInNewContext(readFileSync(path.join(__dirname,"audio.js"),"utf8"),context);
const size=1920;
const worklet=new Worklet({processorOptions:{frame:size,delay:3}});
const frame=(seq,epoch,level)=>worklet.port.onmessage({data:{seq,epoch,pcm:new Int16Array(size).fill(level)}});
function pump(blocks){
  const output=[];
  for(let i=0;i<blocks;i++){
    const mic=new Float32Array(128).fill(.25),sink=new Float32Array(128);
    worklet.process([[mic]],[[sink]]);
    context.currentFrame+=128;
    output.push(...sink);
  }
  return output;
}
pump(15); frame(0,1,16000); pump(15); frame(1,1,16000);pump(15);
assert.equal(pump(1)[127],16000/32768);
frame(2,2,0);
const fade=pump(1);
assert.equal(fade[0],16000/32768);
assert.equal(fade[96],0);
assert.ok(fade.slice(1,96).every((x,i)=>x<fade[i]));
assert.ok(pump(13+15).every(x=>x===0));
assert.equal(worklet.misses,0);
for(let i=0;i<captured.length;i++){
  const header=new Uint32Array(captured[i],0,6);
  assert.deepEqual(Array.from(header).slice(0,2),[i,i*size]);
  assert.ok(new Int16Array(captured[i],24,size).every(v=>v===8192));
}
pump(30);
assert.equal(worklet.misses,1);
frame(3,1,16000);
assert.equal(worklet.late,1);
console.log("Captured during output; obsolete slots muted after 96 samples; late slot counted.");
