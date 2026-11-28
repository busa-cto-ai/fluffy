// Run against a temporary recorder using Chromium's synthetic microphone.
const assert = require("node:assert/strict");
const {chromium} = require("playwright");

(async () => {
  const base = process.argv[2];
  const browser = await chromium.launch({headless:true, args:["--use-fake-device-for-media-stream", "--use-fake-ui-for-media-stream"]});
  try {
    const page = await browser.newPage({permissions:["microphone"]});
    const errors = [];
    page.on("pageerror", e=>errors.push(e.message));
    await page.goto(base);
    await page.getByText("0 of 8 saved").waitFor();
    const first = await page.locator("#prompt").textContent();
    await page.getByRole("button",{name:"Start recording"}).click();
    await page.waitForFunction(()=>/Recording · [1-9]/.test(document.querySelector("#status").textContent));
    await page.getByRole("button",{name:"Stop",exact:true}).click();
    await page.locator("audio:not([hidden])").waitFor();
    assert(await page.locator("audio").evaluate(audio=>audio.duration >= .9));
    await page.getByRole("button",{name:"Record again"}).click();
    assert.equal(await page.locator("#prompt").textContent(),first);
    await page.getByRole("button",{name:"Start recording"}).click();
    await page.waitForFunction(()=>/Recording · [1-9]/.test(document.querySelector("#status").textContent));
    await page.getByRole("button",{name:"Stop",exact:true}).click();
    await page.getByRole("button",{name:"Save take"}).click();
    await page.getByText("1 of 8 saved").waitFor();
    await page.reload();
    await page.getByText("1 of 8 saved").waitFor();
    assert.notEqual(await page.locator("#prompt").textContent(),first);
    assert.deepEqual(errors,[]);
    console.log("Capture, preview, retake, save and resume passed.");
  } finally {await browser.close();}
})().catch(e=>{console.error(e);process.exitCode=1;});
