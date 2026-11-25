const fs = require("node:fs");
const path = require("node:path");
const { chromium } = require("playwright");
const {
  installMatchedInput, capturedQuestions, waitForCapture,
} = require("../../b3_evidence/code/browser.cjs");

async function run() {
  const [dir, port = "9023"] = process.argv.slice(2);
  const panel = JSON.parse(fs.readFileSync(path.join(dir, "panel.json")));
  for (const trial of panel) {
    const browser = await chromium.launch({
      headless: true,
      args: ["--use-fake-device-for-media-stream", "--use-fake-ui-for-media-stream", "--disable-audio-output"],
    });
    try {
      const page = await browser.newPage({ permissions: ["microphone"] });
      const errors = [];
      page.on("pageerror", error => errors.push(error.message));
      await page.goto("http://localhost:" + port);
      const wav = path.join(dir, trial.name + ".wav");
      const frames = await installMatchedInput(page, wav);
      await page.locator("#handbook").selectOption(trial.profile);
      await page.evaluate(() => document.addEventListener("duplex-event", ({ detail }) => {
        if (detail.kind === "finished") window.trialReport = detail;
      }));
      await page.getByRole("button", { name: "Start microphone" }).click();
      const stop = page.getByRole("button", { name: "Stop microphone" });
      await stop.waitFor();
      await waitForCapture(page, trial.frames);
      await stop.click();
      await page.getByText("Trial saved", { exact: true }).waitFor();
      const result = await page.evaluate(() => window.trialReport);
      if (!result || errors.length) throw Error(JSON.stringify(errors));
      result.captured_question_sha256 = capturedQuestions(frames, wav, trial);
      fs.writeFileSync(path.join(dir, trial.name + ".json"), JSON.stringify(result, null, 2) + "\n");
      console.log(trial.name, result.session);
    } finally {
      await browser.close();
    }
  }
}
run().catch(error => {
  console.error(error);
  process.exitCode = 1;
});
