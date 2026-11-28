// Browser transport shared by the duplex trials. The worklet clocks both directions.
const get = id => document.getElementById(id);
const toggle = get("toggle");
const sample = get("sample");
const state = get("state");
let current;

function log(message) {
  const item = document.createElement("li");
  item.textContent = message;
  get("events").prepend(item);
  if (get("events").children.length > 14) get("events").lastChild.remove();
}

function closeTrial(trial, message) {
  if (current !== trial) return;
  current = null;
  trial.mic?.getTracks().forEach(track => track.stop());
  trial.node?.disconnect();
  trial.input?.disconnect();
  if (trial.ctx && trial.ctx.state !== "closed") trial.ctx.close();
  trial.ws?.close();
  toggle.textContent = "Start microphone";
  toggle.disabled = false;
  if (sample) sample.disabled = false;
  get("meter").value = 0;
  state.textContent = message;
  document.dispatchEvent(new Event("duplex-closed"));
}

function stop(trial) {
  if (!trial.active) return;
  trial.active = false;
  toggle.disabled = true;
  state.textContent = "Saving trial…";
  trial.node.port.onmessage = null;
  trial.ws.send(JSON.stringify({
    kind: "stop", baseLatency: trial.ctx.baseLatency, outputLatency: trial.ctx.outputLatency,
    echoCancellation: trial.mic?.getAudioTracks()[0]?.getSettings().echoCancellation,
  }));
}

document.addEventListener("duplex-control", ({detail}) => {
  if (current?.active) current.ws.send(JSON.stringify(detail));
});

async function start(recorded) {
  if (current) return;
  const trial = {active: false, heardAnswer: false};
  current = trial;
  toggle.disabled = true;
  if (sample) sample.disabled = true;
  get("counts").textContent = "";
  get("events").replaceChildren();
  state.textContent = recorded ? "Loading recording…" : "Opening microphone…";
  document.dispatchEvent(new Event("duplex-opening"));

  try {
    const ctx = trial.ctx = new AudioContext({sampleRate: 24000});
    await ctx.resume();
    if (ctx.sampleRate !== 24000) throw Error("This trial requires 24 kHz browser audio.");
    await ctx.audioWorklet.addModule("/audio.js");
    if (recorded) {
      const response = await fetch(sample.dataset.url);
      if (!response.ok) throw Error("The question recording could not be loaded.");
      const audio = await ctx.decodeAudioData(await response.arrayBuffer());
      const source = ctx.createBufferSource();
      source.buffer = audio;
      // This fixture ends in half a second of silence. Keep the audio clock alive for the reply.
      source.loop = true;
      source.loopStart = audio.duration - 0.25;
      source.loopEnd = audio.duration;
      trial.input = source;
    } else {
      if (!navigator.mediaDevices?.getUserMedia) throw Error("Open this page on localhost to use the microphone.");
      trial.mic = await navigator.mediaDevices.getUserMedia({
        audio: {channelCount: 1, echoCancellation: true, autoGainControl: true, noiseSuppression: true},
      });
    }
    await ctx.suspend();
    if (!recorded) trial.input = ctx.createMediaStreamSource(trial.mic);
    state.textContent = "Connecting to model…";
    const url = new URL("/chat", location.href);
    url.protocol = location.protocol === "https:" ? "wss:" : "ws:";
    const ws = trial.ws = new WebSocket(url);
    ws.binaryType = "arraybuffer";
    ws.onclose = () => closeTrial(trial, "Connection closed");
    ws.onerror = () => closeTrial(trial, "Could not connect. Close any other microphone session and retry.");
    let sent = 0, returned = 0, voiced = 0, misses = 0, quiet = 0;
    function showCounts() {
      get("counts").textContent = `Captured ${sent} · Returned ${returned} · Audible frames ${voiced} · Missed playout slots ${misses}`;
      document.dispatchEvent(new CustomEvent("duplex-levels", {detail:{sent, returned, voiced, misses}}));
    }
    ws.onmessage = async ({data}) => {
      if (trial !== current) return;
      try {
        if (typeof data !== "string") {
          returned++;
          if (trial.active) {
            const [seq, epoch] = new Uint32Array(data, 0, 2);
            trial.node.port.postMessage({seq, epoch, pcm: new Int16Array(data, 8)}, [data]);
          }
          return;
        }
        const event = JSON.parse(data);
        if (Number.isInteger(event.invalidate_epoch) && trial.node) {
          trial.node.port.postMessage({invalidate:true, epoch:event.invalidate_epoch});
        }
        document.dispatchEvent(new CustomEvent("duplex-event", {detail:event}));
        if (event.kind === "ready") {
          const node = trial.node = new AudioWorkletNode(ctx, "b2-duplex", {
            outputChannelCount:[1], processorOptions:{frame:event.frame, delay:event.delay},
          });
          trial.active = true;
          node.port.onmessage = ({data: packet}) => {
            if (!trial.active || ws.readyState !== WebSocket.OPEN) return;
            const input = new Int16Array(packet, 24, event.frame);
            const played = new Int16Array(packet, 24 + 2 * event.frame, event.frame);
            get("meter").value = Math.sqrt(input.reduce((s,v) => s + v*v, 0) / input.length) / 32768;
            const audible = played.some(x => Math.abs(x) > 128);
            voiced += Number(audible);
            quiet = audible ? 0 : quiet + 1;
            misses = new Uint32Array(packet, 0, 6)[3];
            ws.send(packet);
            sent++;
            showCounts();
            if (recorded && ((trial.heardAnswer && voiced && quiet >= 14) || sent >= 250)) {
              if (!voiced) log("The recording finished without audible output.");
              stop(trial);
            }
          };
          trial.input.connect(node);
          node.connect(ctx.destination);
          if (recorded) trial.input.start();
          document.dispatchEvent(new Event("duplex-started"));
          await ctx.resume();
          toggle.disabled = false;
          toggle.textContent = recorded ? "Stop recording trial" : "Stop microphone";
          state.textContent = recorded ? "Running recorded question" : "Listening";
          log(`Running ${event.device.toUpperCase()} · speech ${event.sha256.slice(0,12)}`);
        } else if (event.kind === "onset") log("Input signal detected");
        else if (event.kind === "interrupt") log("Interrupted previous answer");
        else if (event.kind === "decision") log(event.label === "other"
          ? "No matching request" : `Heard ${event.label} (${Math.round(event.confidence*100)}%)`);
        else if (event.kind === "reply") {
          trial.heardAnswer = true;
          log(event.label === "unknown" ? "No matching handbook question" : "Generating answer for " + event.label);
        }
        else if (event.kind === "grounded") trial.heardAnswer = true;
        else if (event.kind === "finished") {
          showCounts();
          log("Session " + event.session);
          for (const cut of event.corrections) log(cut.audible_overlap
            ? `Last audible sample ${cut.stop_ms} ms after correction onset` : "Interruption outside audible playback");
          closeTrial(trial, "Trial saved");
        }
      } catch (err) { closeTrial(trial, err.message); }
    };
  } catch (err) {
    closeTrial(trial, err.name === "NotAllowedError" ? "Microphone access was denied. Allow it in your browser and retry." : err.message);
  }
}

toggle.onclick = () => current ? stop(current) : start(false);
if (sample) sample.onclick = () => start(true);
