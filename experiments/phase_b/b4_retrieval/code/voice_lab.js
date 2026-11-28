// Topic selection changes only the suggested wording and the recorded input audio.
const el = id => document.getElementById(id);
const menu = el("handbook");
const topics = [...document.querySelectorAll("input[name=topic]")];
let applied = menu.value, runningSample = false, connected = false;

function selectedQuestion() {
  const topic = topics.find(input => input.checked);
  el("question").textContent = "“" + topic.dataset.question + "”";
  el("sample").dataset.url = "/questions/" + topic.value + ".wav";
  const next = (topic.value === "badge" ? topics[0] : topics[1]).dataset.question;
  el("next-turn").textContent = "With the microphone on, interrupt the answer with “" + next +
    "”";
}
topics.forEach(input => input.addEventListener("change", selectedQuestion));
el("sample").addEventListener("click", () => { runningSample = true; });

function showEditionFacts() {
  for (const group of document.querySelectorAll("[data-facts]")) group.hidden = group.dataset.facts !== menu.value;
}

function resetTurn() {
  showEditionFacts();
  el("plan").textContent = "The next answer will appear here.";
  el("turn-status").textContent = "Awaiting input";
  for (const key of ["request","query","read"]) el(key).textContent = "—";
  el("hits-panel").hidden = true;
  el("hits-panel").open = false;
  el("candidates").replaceChildren();
  el("passage").textContent = menu.selectedOptions[0].dataset.description;
  el("edition").textContent = "";
}
function applyHandbook() {
  menu.disabled = true;
  el("handbook-state").textContent = "Switching handbook…";
  document.dispatchEvent(new CustomEvent("duplex-control", {detail:{kind:"handbook", profile:menu.value}}));
}
menu.addEventListener("change", () => {
  resetTurn();
  if (connected) applyHandbook();
});
selectedQuestion();
resetTurn();
const handbookHelp = "You can switch handbooks while the microphone is on.";
el("handbook-state").textContent = handbookHelp;
document.addEventListener("duplex-opening", () => {
  resetTurn(); menu.disabled = true;
  for (const input of topics) input.disabled = runningSample;
});
document.addEventListener("duplex-started", () => {
  connected = true;
  applyHandbook();
});
document.addEventListener("duplex-closed", () => {
  runningSample = false; connected = false; menu.disabled = false;
  for (const input of topics) input.disabled = false;
  el("handbook-state").textContent = handbookHelp;
});
document.addEventListener("duplex-event", ({detail:e}) => {
  switch (e.kind) {
    case "handbook":
      applied = menu.value = e.profile;
      menu.disabled = false;
      resetTurn();
      el("handbook-state").textContent = "Active · you can switch handbooks now.";
      break;
    case "invalid_handbook":
      menu.value = applied;
      menu.disabled = false;
      resetTurn();
      el("handbook-state").textContent = "Selection unavailable. Previous handbook is active.";
      break;
    case "onset":
      resetTurn();
      el("turn-status").textContent = "Input detected";
      break;
    case "interrupt":
      el("turn-status").textContent = "Interrupted";
      break;
    case "question":
      el("request").textContent = topics.find(input => input.value === e.intent)?.labels[0].textContent.trim() ?? e.intent;
      break;
    case "lookup":
      el("turn-status").textContent = "Searching handbook…";
      break;
    case "search":
      el("query").textContent = e.query;
      el("hits-title").textContent = "Search results (" + e.candidates.length + ")";
      el("hits-panel").hidden = false;
      el("candidates").replaceChildren(...e.candidates.map(row => {
        const item = document.createElement("li");
        const edition = {"Current handbook edition": "Current copy", "Archived handbook edition": "Older copy"}[row.preview] ?? row.preview;
        item.textContent = row.title + " · " + edition + " · " + row.source + " · rev " + row.version;
        return item;
      }));
      break;
    case "read":
      el("read").textContent = e.source + " · rev " + e.version + " · search " + e.search_id + " / result " + e.doc_slot;
      el("candidates").children[e.doc_slot]?.classList.add("selected");
      break;
    case "accepted":
      el("passage").textContent = e.text;
      el("edition").textContent = e.source + " · rev " + e.version;
      break;
    case "no_read":
    case "tool_failure":
      el("read").textContent = e.reason;
      el("passage").textContent = "No passage was accepted for this turn.";
      break;
    case "superseded":
      el("turn-status").textContent = "Previous lookup cancelled";
      break;
    case "decision":
      el("request").textContent = "Direct speech · " + e.label;
      if (e.label === "other") {
        el("plan").textContent = "Try one of the suggested questions.";
        el("turn-status").textContent = "No reply selected";
      }
      break;
    case "abstain":
      el("request").textContent = e.reason === "low_topic_confidence"
        ? "Uncertain match · " + (topics.find(input => input.value === e.intent)?.labels[0].textContent.trim() ?? e.intent)
        : "No matching handbook question";
      el("passage").textContent = "No handbook passage used.";
      break;
    case "reply":
    case "grounded":
      el("plan").textContent = e.label === "unknown" ? "I don’t know" : e.label;
      el("turn-status").textContent = "Selected answer";
      break;
  }
});
