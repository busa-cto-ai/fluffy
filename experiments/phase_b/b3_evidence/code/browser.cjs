const fs=require("node:fs"),path=require("node:path"),{execFileSync}=require("node:child_process");
const {createHash}=require("node:crypto");
const {chromium}=require("playwright");
async function waitForCapture(page,frames){
 await page.waitForFunction(n=>{
  const count=document.querySelector("#counts").textContent.match(/Captured (\d+)/);
  return count && Number(count[1])>=n;
 },frames,{timeout:60000});
}
async function waitAfterAnswer(page,number,ticks){
 const event=await page.waitForFunction(n=>window.trialEvents.filter(e=>e.kind==="grounded")[n-1],number,{timeout:45000});
 const answer=await event.jsonValue();
 await waitForCapture(page,answer.tick+ticks);
}
// Matched trials feed fixed PCM to the real AudioWorklet on its own clock.
// Keep Chromium's file-backed microphone for the existing duplex controls.
async function installMatchedInput(page,wavPath){
 await page.evaluate(encoded=>{
  const bytes=Uint8Array.from(atob(encoded),c=>c.charCodeAt(0));
  const samples=new Int16Array(bytes.buffer);
  AudioContext.prototype.createMediaStreamSource=function(){
   const source=this.createBufferSource();
   const pcm=this.createBuffer(1,samples.length,24000);
   const channel=pcm.getChannelData(0);
   for(let i=0;i<samples.length;i++)channel[i]=samples[i]/32768;
   source.buffer=pcm;
   // Keep sending the silent tail until capture stops on a complete frame.
   source.loop=true;
   source.loopStart=pcm.duration-0.25;
   source.loopEnd=pcm.duration;
   source.start();
   return source;
  };
 },fixturePcm(wavPath).toString("base64"));
 const frames=[];
 page.on("websocket",socket=>socket.on("framesent",({payload})=>{
  if(Buffer.isBuffer(payload)){
   const micBytes=(payload.length-24)/2;
   frames.push(payload.subarray(24,24+micBytes));
  }
 }));
 return frames;
}
function fixturePcm(wavPath){
 const wav=fs.readFileSync(wavPath);
 for(let i=12;i+8<=wav.length;){
  const size=wav.readUInt32LE(i+4);
  if(wav.toString("ascii",i,i+4)==="data")return wav.subarray(i+8,i+8+size);
  i+=8+size+(size%2);
 }
 throw Error("Missing PCM in "+wavPath);
}
function capturedQuestions(frames,wavPath,trial){
 const pcm=fixturePcm(wavPath);
 const capture=Buffer.concat(frames);
 let next=0;
 return trial.question_ranges.map(([start,end])=>{
  const question=pcm.subarray(start*2,end*2);
  const offset=capture.indexOf(question,next);
  if(offset<0)return null;
  next=offset+question.length;
  return createHash("sha256").update(capture.subarray(offset,next)).digest("hex");
 });
}
async function run(){
 const [dir,port="9021"]=process.argv.slice(2);
 for(const trial of JSON.parse(fs.readFileSync(path.join(dir,"panel.json")))){
  const fake=path.resolve(dir,trial.name+"-48k.wav");
  execFileSync("ffmpeg",["-y","-nostdin","-loglevel","error","-i",path.join(dir,trial.name+".wav"),"-ar","48000",fake]);
  const browser=await chromium.launch({headless:true,args:["--use-fake-device-for-media-stream","--use-fake-ui-for-media-stream","--mute-audio","--disable-audio-output","--use-file-for-fake-audio-capture="+fake+"%noloop"]});
  try{
   const page=await browser.newPage({permissions:["microphone"]});
   const errors=[];
   page.on("pageerror",e=>errors.push(e.message));
   await page.goto("http://127.0.0.1:"+port);
   await page.evaluate(()=>{window.trialEvents=[];document.addEventListener("duplex-event",({detail})=>window.trialEvents.push(detail));});
   const wavPath=path.join(dir,trial.name+".wav");
   const matchedFrames=trial.expected_notes?await installMatchedInput(page,wavPath):null;
   if(trial.name==="badge-note-only")await page.locator("#note1").fill("");
   await page.getByRole("button",{name:"Start microphone"}).click();
   await page.getByRole("button",{name:"Stop microphone"}).waitFor();
   const frameSize=await page.evaluate(()=>window.trialEvents.find(e=>e.kind==="ready").frame);
   if(trial.name==="friday-only"){
    await waitAfterAnswer(page,1,36);
    await page.locator("#note1").fill(trial.expected_notes[1][0]);
    await page.getByRole("button",{name:"Supply notes"}).click();
    await waitAfterAnswer(page,2,36);
    await page.getByRole("button",{name:"Withhold notes"}).click();
   }
   if(trial.name==="swap-withhold"){
    for(const [i,b] of ["Swap facts","Withhold notes"].entries()){
     await waitAfterAnswer(page,i+1,36);
     await page.getByRole("button",{name:b}).click();
    }
   }
   if(trial.name==="mid-speech-swap"){
    await waitAfterAnswer(page,1,11);
    await page.getByRole("button",{name:"Swap facts"}).click();
   }
   // The browser audio clock can lag wall time. Save only after the worklet
   // has captured the complete microphone fixture, including its silent tail.
   const requiredFrames=Math.ceil(trial.seconds*24000/frameSize);
   await waitForCapture(page,requiredFrames);
   await page.getByRole("button",{name:"Stop microphone"}).click();
   await page.getByText("Trial saved",{exact:true}).waitFor();
   const report=await page.evaluate(()=>window.trialEvents.find(e=>e.kind==="finished"));
   if(errors.length || !report)throw Error(JSON.stringify(errors));
   if(matchedFrames)report.captured_question_sha256=capturedQuestions(matchedFrames,wavPath,trial);
   fs.writeFileSync(path.join(dir,trial.name+".json"),JSON.stringify(report,null,2)+"\n");
   console.log(trial.name,report.session);
  }finally{await browser.close();}
 }
}
module.exports={installMatchedInput,capturedQuestions,waitForCapture};
if(require.main===module)run().catch(e=>{console.error(e);process.exitCode=1;});
