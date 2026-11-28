// Exercise both browser input paths against the running local assistant.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const { chromium } = require("playwright");
const { installMatchedInput } = require("../../../phase_b/b3_evidence/code/browser.cjs");

async function main() {
  const [port = "9037", directory = "runs/receptionist-service-fusion-01"] = process.argv.slice(2);
  const output = path.join(directory, "live-ui-check");
  fs.mkdirSync(output, { recursive: true });
  const browser = await chromium.launch({
    args: ["--use-fake-ui-for-media-stream", "--use-fake-device-for-media-stream", "--disable-audio-output"],
  });
  try {
    const page = await browser.newPage({ viewport: { width: 1200, height: 900 } });
    page.setDefaultTimeout(45000);
    const errors = [];
    page.on("pageerror", e => errors.push(e.message));
    await page.goto("http://127.0.0.1:" + port);
    await page.evaluate(() => {
      window.trialEvents = [];
      document.addEventListener("duplex-event", ({detail}) => window.trialEvents.push(detail));
    });
    const results = [];
    for (const [edition, literal] of [["visits-first","10am"],["visits-second","9am"],["empty",null]]) {
      await page.selectOption("#handbook", edition);
      await page.evaluate(() => { window.trialEvents.length = 0; });
      await page.getByRole("button", {name:"Run recorded question"}).click();
      await page.waitForFunction(() => window.trialEvents.some(e => e.kind === "finished"));
      await page.getByText("Trial saved", {exact:true}).waitFor();
      const events = await page.evaluate(() => window.trialEvents);
      const summary = events.find(e => e.kind === "finished");
      const turns = events.filter(e => e.kind === "grounded");
      assert.equal(turns.length, 1);
      const [turn] = turns;
      assert.equal(turn.evidence?.value ?? null, literal);
      assert.equal(turn.query, "office schedule");
      assert.equal(turn.source === null, literal === null);
      assert.equal(await page.locator("#plan").innerText(), turn.label);
      assert.deepEqual(await page.locator("#passage mark").allTextContents(), literal ? [literal] : []);
      assert.ok(Number(await page.locator("#voiced").innerText()) > 0);
      assert.equal(summary.grounding_checkpoints.reader.slice(0,12), "153b69e2d96c");
      if (literal === null) assert.equal(turn.label, "I don't know.");
      if (edition === "visits-first") await page.screenshot({path:path.join(output,"desktop.png")});
      results.push({input:"recording", edition, turn, summary});
    }

    // A live microphone session runs the same worklet. Inject known PCM only at the browser source.
    await page.selectOption("#handbook", "visits-first");
    await installMatchedInput(page, path.join(directory,"replay/speech-37/caller-kal-0-1.wav"));
    await page.evaluate(() => { window.trialEvents.length = 0; });
    await page.getByRole("button", {name:"Start microphone"}).click();
    await page.waitForFunction(() => Number(document.querySelector("#voiced").textContent) >= 15);
    const turn = await page.evaluate(() => window.trialEvents.find(e => e.kind === "grounded"));
    assert.equal(turn.evidence.value, "10am");
    await page.selectOption("#handbook", "visits-second");
    await page.waitForFunction(() => window.trialEvents.some(e => e.kind === "handbook" && e.profile === "visits-second"));
    await page.selectOption("#handbook","visits-first");
    await page.waitForFunction(() => window.trialEvents.some(e => e.kind === "invalid_handbook"));
    assert.equal(await page.locator("#handbook").inputValue(), "visits-second");
    await page.getByRole("button",{name:"Stop microphone"}).click();
    await page.getByText("Trial saved", {exact:true}).waitFor();
    const summary = await page.evaluate(() => window.trialEvents.find(e => e.kind === "finished"));
    results.push({input:"injected microphone", turn, summary});
    await page.setViewportSize({width:390,height:840});
    await page.screenshot({path:path.join(output,"mobile.png"),fullPage:true});
    assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
    assert.deepEqual(errors, []);
    fs.writeFileSync(path.join(output,"sessions.json"), JSON.stringify(results,null,2)+"\n");
    console.log(results.map(r => [r.input, r.edition ?? "", r.turn.label, r.summary.frames,
      r.summary.playout_misses, r.summary.session]));
  } finally {
    await browser.close();
  }
}
main().catch(e => { console.error(e); process.exitCode = 1; });
