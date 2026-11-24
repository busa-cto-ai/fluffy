// Exercise the microphone UI in Chromium with an explicitly synthetic capture device.
const {chromium} = require("playwright");
const {join, resolve} = require("node:path");
const {mkdirSync, writeFileSync} = require("node:fs");
const {execFileSync} = require("node:child_process");

async function main() {
  const [input, out] = process.argv.slice(2);
  if (!input || !out) throw new Error("Expected an Alpha fixture WAV and a new results directory");
  mkdirSync(out);
  const mic = resolve(out,"fake-mic.wav");
  execFileSync("ffmpeg",["-nostdin","-v","error","-i",input,"-af","apad=pad_dur=0.4","-ar","48000","-ac","1",mic]);
  const browser = await chromium.launch({headless:true,args:[
    "--use-fake-device-for-media-stream","--use-fake-ui-for-media-stream","--mute-audio",
    "--use-file-for-fake-audio-capture="+mic]});
  try {
    const page = await browser.newPage({permissions:["microphone"]});
    const errors = [];
    page.on("pageerror", e => errors.push(e.message));
    await page.goto("http://127.0.0.1:9003/");
    await page.getByRole("button",{name:"Start panel"}).click();
    const reportLink = page.getByRole("link",{name:"View report"});
    const url = new URL(await reportLink.getAttribute("href"),page.url()).href;
    const first = await (await page.request.get(url)).json();
    if (first.source !== "synthetic-browser") throw new Error("Expected a synthetic test server");
    const firstScore = url.replace(/report$/,"score/short-alpha");
    const silent = Buffer.alloc(960*2*10);
    const emptyStatus = (await page.request.post(firstScore,{data:silent})).status();
    for(let i=0;i<7;i++){
      await page.getByRole("button",{name:"Record prompt"}).click();
      const stop = page.getByRole("button",{name:"Stop and score"});
      await stop.waitFor();
      await page.waitForTimeout(930);
      const scored=page.waitForResponse(r=>r.url().includes("/score/"));
      await stop.click();
      const response=await scored;
      if (!response.ok()) throw new Error(await response.text());
    }
    const last=await (await page.request.get(url)).json();
    const audible=Buffer.alloc(960*2*10);
    for(let i=0;i<audible.length;i+=2) audible.writeInt16LE(250,i);
    const duplicateStatus = (await page.request.post(firstScore,{data:audible})).status();
    const checks={synthetic:last.source==="synthetic-browser",complete:last.complete&&last.rows.length===7,
      both_arms:last.rows.every(r=>r.arms.original&&r.arms.candidate),
      silence_rejected:emptyStatus===400,duplicate_rejected:duplicateStatus===409,no_page_errors:errors.length===0};
    writeFileSync(join(out,"report.json"),JSON.stringify({checks,errors,source:last.source,rows:last.rows.length},null,2)+"\n");
    console.log(checks);
    if(!Object.values(checks).every(Boolean))process.exitCode=1;
  } finally {await browser.close();}
}

main().catch(err=>{console.error(err);process.exitCode=1;});
