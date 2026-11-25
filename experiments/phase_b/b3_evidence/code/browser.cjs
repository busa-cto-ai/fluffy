const fs=require("node:fs"),path=require("node:path"),{execFileSync}=require("node:child_process");
const {chromium}=require("playwright");
async function run(){
 const [dir,port="9021"]=process.argv.slice(2);
 for(const trial of JSON.parse(fs.readFileSync(path.join(dir,"panel.json")))){
  const fake=path.resolve(dir,trial.name+"-48k.wav");
  execFileSync("ffmpeg",["-y","-nostdin","-loglevel","error","-i",path.join(dir,trial.name+".wav"),"-ar","48000",fake]);
  const browser=await chromium.launch({headless:true,args:["--use-fake-device-for-media-stream","--use-fake-ui-for-media-stream","--mute-audio","--use-file-for-fake-audio-capture="+fake+"%noloop"]});
  try{
   const page=await browser.newPage({permissions:["microphone"]});
   const errors=[];
   page.on("pageerror",e=>errors.push(e.message));
   await page.goto("http://127.0.0.1:"+port);
   await page.evaluate(()=>{window.trialEvents=[];document.addEventListener("duplex-event",({detail})=>window.trialEvents.push(detail));});
   await page.getByRole("button",{name:"Start microphone"}).click();
   await page.getByRole("button",{name:"Stop microphone"}).waitFor();
   const started=Date.now();
   if(trial.name==="swap-withhold"){
    for(const [i,b] of ["Swap facts","Withhold notes"].entries()){
     await page.waitForFunction(n=>window.trialEvents.filter(e=>e.kind==="grounded").length>=n,i+1,{timeout:15000});
     await page.waitForTimeout(2900); // let the full answer finish first
     await page.getByRole("button",{name:b}).click();
    }
   }
   if(trial.name==="mid-speech-swap"){
    await page.waitForFunction(()=>window.trialEvents.some(e=>e.kind==="grounded"));
    await page.waitForTimeout(850);
    await page.getByRole("button",{name:"Swap facts"}).click();
   }
   await page.waitForTimeout(Math.max(0,trial.seconds*1000-(Date.now()-started)));
   await page.getByRole("button",{name:"Stop microphone"}).click();
   await page.getByText("Trial saved",{exact:true}).waitFor();
   const report=await page.evaluate(()=>window.trialEvents.find(e=>e.kind==="finished"));
   if(errors.length || !report)throw Error(JSON.stringify(errors));
   fs.writeFileSync(path.join(dir,trial.name+".json"),JSON.stringify(report,null,2)+"\n");
   console.log(trial.name,report.session);
  }finally{await browser.close();}
 }
}
run().catch(e=>{console.error(e);process.exitCode=1;});
