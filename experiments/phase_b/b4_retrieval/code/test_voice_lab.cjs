// Run the suggested questions through the browser's actual audio input and output.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const {chromium} = require("playwright");

async function checkEditionFacts(page) {
  const {documents} = require("../data/catalog.json");
  const byId = new Map(documents.map(doc => [doc.id, doc]));
  const standard = ["h17","d93","x74"];
  const updated = ["q62","a08","b29"];
  assert.deepEqual(await page.locator("#handbook option").allTextContents(),
    ["Standard handbook", "Updated handbook", "Empty handbook"]);
  for (const [profile, contents] of [
    ["standard", standard], ["alternate", updated], ["empty", []], ["standard", standard],
  ]) {
    await page.selectOption("#handbook", profile);
    const visible = page.locator("#facts [data-facts]:visible");
    assert.equal(await visible.count(), 1);
    assert.equal(await visible.getAttribute("data-facts"), profile);
    assert.deepEqual(await visible.locator("li").allTextContents(),
      contents.map(id => byId.get(id).sections.entry));
    if (!contents.length) assert.equal(await visible.innerText(), "No facts in this handbook.");
  }
}

async function main() {
  const [out, port = "9038"] = process.argv.slice(2);
  if (out !== "--facts-only") fs.mkdirSync(out, {recursive:true});
  const browser = await chromium.launch({args:["--disable-audio-output"]});
  try {
    const page = await browser.newPage({viewport:{width:1200,height:900}});
    page.setDefaultTimeout(45000);
    const errors = [];
    page.on("pageerror", err => errors.push(err.message));
    await page.goto("http://127.0.0.1:" + port);
    await page.getByRole("heading",{name:"B4 handbook assistant"}).waitFor();
    await checkEditionFacts(page);
    if (out === "--facts-only") {
      assert.deepEqual(errors, []);
      console.log("All three handbook selections show their own facts.");
      return;
    }
    await page.evaluate(() => {
      window.trialEvents = [];
      document.addEventListener("duplex-event", ({detail}) => window.trialEvents.push(detail));
    });
    const rows = [];
    const trials = [];
    for (const [topic,original,updated,source] of [
      ["hours","seven","eleven","h17"], ["badge","east","west","d93"],
      ["light","red","blue","x74"],
    ]) {
      trials.push([topic,"standard",original,source],[topic,"alternate",updated,source],[topic,"empty","unknown",null]);
    }
    assert.equal(await page.locator("#voice").count(), 0);
    for (const [topic,profile,fact,source] of trials) {
      const radio = page.locator('input[name="topic"][value="'+topic+'"]');
      await radio.locator("..").click();
      assert.equal(await radio.isChecked(), true);
      assert.equal(await page.locator("#question").innerText(), "“"+await radio.getAttribute("data-question")+"”");
      await page.selectOption("#handbook", profile);
      assert.equal(await page.locator("[data-facts]:visible").getAttribute("data-facts"), profile);
      assert.equal(await page.locator('input[name=topic]').count(), 3);
      await page.evaluate(() => { window.trialEvents = []; });
      await page.getByRole("button", {name:"Run recorded question"}).click();
      await page.getByText("Trial saved", {exact:true}).waitFor();
      const events = await page.evaluate(() => window.trialEvents);
      const turns = events.filter(e => e.kind === "grounded");
      const accepted = events.find(e => e.kind === "accepted");
      const summary = events.find(e => e.kind === "finished");
      assert.deepEqual(turns.map(e => e.label), [fact]);
      assert.equal(accepted?.source ?? null, source);
      assert.equal(await page.locator("#query").innerText(), events.find(e => e.kind === "search").query);
      if (accepted) {
        assert.equal(await page.locator("#passage").innerText(), accepted.text);
        assert.ok((await page.locator("[data-facts]:visible").innerText()).includes(accepted.text));
      }
      assert.equal(summary.grounding_checkpoints.reader,
        "27e0093acf24985ede1228ed9546ea9d82e1e258f573d8918e2ffe4a0d0bd3ae");
      assert.equal(summary.speech_sha256,
        "10061fdf5a9d1d0c89d47eae1ced2cab5e9f99c4e81d53492a8028702bc335d5");
      assert.equal(summary.corrections.length, 0);
      assert.ok(Number(await page.locator("#voiced").innerText()) > 0);
      assert.equal(await page.locator("#handbook").isEnabled(), true);
      if (!rows.length) await page.screenshot({path:path.join(out,"desktop.png"),fullPage:true});
      rows.push({topic,profile,fact,source,session:summary.session,frames:summary.frames,
        missed:summary.playout_misses,missing:summary.missing_mic_samples});
      console.log(topic,profile,fact,summary.session);
    }
    await page.setViewportSize({width:390,height:844});
    await page.screenshot({path:path.join(out,"mobile.png"),fullPage:true});
    assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
    assert.deepEqual(errors, []);
    fs.writeFileSync(path.join(out,"sessions.json"), JSON.stringify(rows,null,2)+"\n");
  } finally { await browser.close(); }
}
main().catch(error => {console.error(error); process.exitCode=1;});
