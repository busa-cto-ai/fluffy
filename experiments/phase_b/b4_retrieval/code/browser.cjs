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
      await page.goto("http://localhost:" + port + "/?view=replay");
      const wav = path.join(dir, trial.name + ".wav");
      const frames = await installMatchedInput(page, wav);
      if (trial.echo) {
        // Return a delayed copy of real worklet output to the fake microphone.
        await page.evaluate(({gain, delay}) => {
          const source = AudioContext.prototype.createMediaStreamSource;
          const connect = AudioWorkletNode.prototype.connect;
          let mic;
          AudioContext.prototype.createMediaStreamSource = function(stream) {
            mic = this.createGain();
            source.call(this, stream).connect(mic);
            return mic;
          };
          AudioWorkletNode.prototype.connect = function(destination) {
            const lag = this.context.createDelay();
            const level = this.context.createGain();
            lag.delayTime.value = delay;
            level.gain.value = gain;
            connect.call(this, lag).connect(level).connect(mic);
            return connect.call(this, destination);
          };
        }, trial.echo);
      }
      await page.locator("#handbook").selectOption(trial.profile);
      await page.evaluate(() => document.addEventListener("duplex-event", ({ detail }) => {
        if (detail.kind === "finished") window.trialReport = detail;
      }));
      await page.getByRole("button", { name: "Start microphone" }).click();
      const stop = page.getByRole("button", { name: "Stop microphone" });
      await stop.waitFor();
      for (const change of trial.handbook_changes ?? []) {
        await waitForCapture(page, change.capture_frame);
        await page.locator("#handbook").selectOption(change.profile);
      }
      await waitForCapture(page, trial.frames);
      await stop.click();
      await page.getByText("Trial saved", { exact: true }).waitFor();
      const result = await page.evaluate(() => window.trialReport);
      if (!result || errors.length) throw Error(JSON.stringify(errors));
      result.captured_question_sha256 = capturedQuestions(frames, wav, trial);
      if (trial.echo) {
        // The caller bytes overlap echo on a correction. Keep the mixed-input
        // measurement separate from the normal byte-exact microphone controls.
        const begin = Math.ceil(trial.question_ranges[0][1] / 1920);
        const end = trial.question_ranges[1] ? Math.floor(trial.question_ranges[1][0] / 1920) : frames.length;
        result.echo_only_frames_above_gate = frames.slice(begin, end).filter(bytes => {
          let sum = 0;
          for (let i=0; i<bytes.length; i+=2) sum += bytes.readInt16LE(i) ** 2;
          return Math.sqrt(sum / (bytes.length / 2)) / 32768 >= 0.006;
        }).length;
        if (!result.echo_only_frames_above_gate) throw Error("Echo did not reach the microphone");
      }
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
