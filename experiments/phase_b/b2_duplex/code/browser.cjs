const fs=require("node:fs"),path=require("node:path"),{execFileSync}=require("node:child_process");
const {chromium}=require("playwright");
async function run(){
  const [dir,port="9015",only]=process.argv.slice(2);
  const panel=JSON.parse(fs.readFileSync(path.join(dir,"panel.json")));
  for(const trial of panel.filter(x=>!only||x.name===only)){
    const fake=path.resolve(dir,trial.name+"-48k.wav");
    execFileSync("ffmpeg",["-y","-nostdin","-loglevel","error","-i",path.join(dir,trial.name+".wav"),"-ar","48000",fake]);
    const browser=await chromium.launch({headless:true,args:["--use-fake-device-for-media-stream","--use-fake-ui-for-media-stream","--mute-audio","--use-file-for-fake-audio-capture="+fake+"%noloop"]});
    try{
      const page=await browser.newPage({permissions:["microphone"]});
      const events=[],errors=[];
      page.on("pageerror",e=>errors.push(e.message));
      page.on("websocket",socket=>socket.on("framereceived",({payload})=>{
        if(typeof payload==="string")events.push(JSON.parse(payload));
      }));
      await page.goto("http://127.0.0.1:"+port);
      await page.getByRole("button",{name:"Start microphone"}).click();
      await page.getByRole("button",{name:"Stop microphone"}).waitFor();
      await page.waitForTimeout(trial.duration*1000);
      await page.getByRole("button",{name:"Stop microphone"}).click();
      await page.getByText("Trial saved",{exact:true}).waitFor();
      const summary=events.find(e=>e.kind==="finished");
      if(errors.length || !summary)throw Error(JSON.stringify({errors,events}));
      fs.writeFileSync(path.join(dir,trial.name+".json"),JSON.stringify({trial,errors,summary},null,2)+"\n");
      console.log(trial.name,summary.session,summary.corrections,summary.playout_misses,events.filter(e=>e.kind==="decision").map(e=>e.label));
    }finally{await browser.close();}
  }
}
run().catch(e=>{console.error(e);process.exitCode=1;});
