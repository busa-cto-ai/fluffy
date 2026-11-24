// Run against the loopback server with Playwright and its Chromium installed.
const { chromium } = require("playwright");
const { mkdirSync, writeFileSync } = require("node:fs");
const { join, resolve } = require("node:path");
const { execFileSync } = require("node:child_process");

async function main() {
  const [input, output, port = "9000"] = process.argv.slice(2);
  if (!input || !output) throw new Error("Usage: node browser_probe.cjs INTERRUPT_USER_WAV NEW_RUN_DIRECTORY");
  if (!/^\d{1,5}$/.test(port) || Number(port)>65535) throw new Error("Invalid local port");
  mkdirSync(output);
  const fixture = resolve(output, "fake-mic.wav");
  execFileSync("ffmpeg", ["-nostdin", "-v", "error", "-i", input, "-af", "adelay=1400",
    "-ar", "48000", "-ac", "1", fixture]);
  const browser = await chromium.launch({headless:true, args:[
    "--use-fake-device-for-media-stream", "--use-fake-ui-for-media-stream", "--mute-audio",
    "--use-file-for-fake-audio-capture=" + fixture
  ]});
  try {
    const page = await browser.newPage({permissions:["microphone"]});
    const errors = [], events = [], sequence = [];
    page.on("pageerror", error => errors.push(error.message));
    page.on("websocket", socket => socket.on("framereceived", ({payload}) => {
      if (typeof payload === "string") events.push(JSON.parse(payload));
      else sequence.push(payload.readUInt32LE(0));
    }));
    await page.goto("http://127.0.0.1:" + port + "/");
    await page.getByRole("button", {name:"Start microphone"}).click();
    await page.waitForTimeout(6950);
    const status = await page.locator("#status").innerText();
    const ui = await page.locator("#events").innerText();
    const stop = page.getByRole("button", {name:"Stop microphone"});
    if (await stop.count()) await stop.click();
    const records = events.filter(e => e.kind === "evidence").map(e => e.record.source_id);
    const checks = {
      connected: status === "Listening",
      consecutive: sequence.length > 100 && sequence.every((n, i) => n === i + 1),
      cut: events.some(e => e.kind === "barge_in"),
      corrected: records.join(",") === "shipment_A148,shipment_A184",
      no_page_errors: errors.length === 0
    };
    const report = {checks, frames:sequence.length, ui, errors, events};
    writeFileSync(join(output, "report.json"), JSON.stringify(report, null, 2) + "\n");
    console.log(checks);
    if (!Object.values(checks).every(Boolean)) process.exitCode = 1;
  } finally {
    await browser.close();
  }
}

main().catch(error => { console.error(error); process.exitCode = 1; });
