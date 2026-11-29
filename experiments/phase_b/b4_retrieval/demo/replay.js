"use strict";

const elem = id => document.getElementById(id);
const audio = elem("audio");
const edition = elem("edition");
const inspect = elem("inspect");
let trial;
let previousStage;

if (new URLSearchParams(location.search).get("embedded") === "1") {
  document.documentElement.classList.add("embedded");
}

function listItems(id, values) {
  const items = values.map(value => {
    const li = document.createElement("li");
    li.textContent = value;
    return li;
  });
  elem(id).replaceChildren(...items);
}

function showFacts() {
  const facts = Object.values(recordedTrials)
    .map(variants => variants[edition.value].passage?.text)
    .filter(Boolean);
  listItems("facts", facts);
  elem("fact-summary").textContent = "All handbook facts (" + facts.length + ")";
  elem("empty-facts").hidden = facts.length > 0;
}

function timeLabel(tick) {
  return (tick * .08).toFixed(2) + " s";
}

function render() {
  const t = audio.currentTime;
  const visible = tick => inspect.checked || t >= tick * .08;
  const searched = visible(trial.search.tick);
  const opened = trial.read && visible(trial.read.tick);
  const published = trial.passage && visible(trial.passage.tick);
  const hasAnswer = inspect.checked || t >= trial.answerTime;
  const state = audio.error ? "Audio unavailable" : audio.ended ? "Finished" :
    audio.paused ? (t > 0 ? "Paused" : "Ready") :
    t >= trial.answerTime ? "B4 speaking" : t >= trial.search.tick * .08 ? "Looking up" : "Question playing";
  const stage = [searched, opened, published, hasAnswer, state].join("|");
  if (previousStage === stage) return;
  previousStage = stage;
  elem("state").textContent = state;
  elem("answer").textContent = hasAnswer ? trial.transcript : "Play the recording to hear B4’s reply.";
  elem("search-meta").textContent = searched ? timeLabel(trial.search.tick) : "Pending";
  elem("search-text").textContent = searched
    ? "“" + trial.search.query + "” · " + trial.search.candidates.length +
      (trial.search.candidates.length === 1 ? " result" : " results")
    : "Waiting for the question.";
  listItems("candidates", searched ? trial.search.candidates.map((hit, slot) =>
    "Slot " + slot + " · " + hit.title + " · " + hit.source + " v" + hit.version) : []);
  if (opened) {
    elem("read-meta").textContent = timeLabel(trial.read.tick);
    elem("read-text").textContent = "Slot " + trial.read.doc_slot + " · " + trial.read.source + " v" + trial.read.version;
  } else if (searched && !trial.read) {
    elem("read-meta").textContent = "Skipped";
    elem("read-text").textContent = "The empty handbook returned no passage.";
  } else {
    elem("read-meta").textContent = "Pending";
    elem("read-text").textContent = "Waiting for a search result.";
  }
  elem("passage").hidden = !published;
  elem("passage").textContent = published ? trial.passage.text : "";
}

function selectTrial() {
  const topic = document.querySelector('input[name="question"]:checked').value;
  audio.pause();
  trial = recordedTrials[topic][edition.value];
  previousStage = undefined;
  elem("question").textContent = trial.question;
  audio.src = trial.audio;
  audio.load();
  showFacts();
  render();
}

elem("topics").addEventListener("change", selectTrial);
edition.addEventListener("change", selectTrial);
inspect.addEventListener("change", render);
for (const event of ["timeupdate", "play", "playing", "pause", "ended", "seeked", "loadedmetadata", "error"]) {
  audio.addEventListener(event, render);
}
selectTrial();

const interruption = elem("interruption");
const interruptionButton = elem("play-interruption");
const interruptionAudio = elem("interruption-audio");
const cues = [...interruption.querySelectorAll("[data-at]")];
const interruptionStatus = elem("interruption-status");
let cueFrame;
let currentCue;

function renderInterruption() {
  const current = cues.findLast(cue => interruptionAudio.currentTime >= Number(cue.dataset.at));
  if (current !== currentCue) {
    currentCue?.removeAttribute("aria-current");
    current?.setAttribute("aria-current", "step");
    currentCue = current;
  }
  const state = interruptionAudio.error ? "Audio unavailable" :
    interruptionAudio.ended ? "Finished" :
    interruptionAudio.paused ? (interruptionAudio.currentTime ? "Paused" : "Ready") : "Playing";
  if (state !== interruptionStatus.textContent) interruptionStatus.textContent = state;
}

interruptionButton.addEventListener("click", async () => {
  interruption.hidden = false;
  interruptionButton.setAttribute("aria-expanded", "true");
  interruptionAudio.currentTime = 0;
  try {
    await interruptionAudio.play();
  } catch {
    interruptionStatus.textContent = "Use the audio controls to play";
  }
});
audio.addEventListener("play", () => interruptionAudio.pause());
function updateCues() {
  renderInterruption();
  if (!interruptionAudio.paused && !interruptionAudio.ended) {
    cueFrame = requestAnimationFrame(updateCues);
  }
}
interruptionAudio.addEventListener("play", () => {
  audio.pause();
  cancelAnimationFrame(cueFrame);
  updateCues();
});
for (const event of ["pause", "ended", "seeked", "error"]) {
  interruptionAudio.addEventListener(event, renderInterruption);
}

if (document.documentElement.classList.contains("embedded") && window.parent !== window) {
  const resize = () => window.parent.postMessage({
    type: "fluffy-replay-resize",
    height: Math.ceil(document.body.getBoundingClientRect().height)
  }, location.origin);
  new ResizeObserver(resize).observe(document.body);
}
