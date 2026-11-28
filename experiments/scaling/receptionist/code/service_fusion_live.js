const el = id => document.getElementById(id);
const menu = el("handbook");
let applied = menu.value, connected = false;

function preview(spans = []) {
  const entry = menu.selectedOptions[0], body = entry.dataset.body;
  el("edition").textContent = entry.dataset.version ? "rev " + entry.dataset.version : "No documents";
  const passage = el("passage");
  passage.replaceChildren();
  if (!body) { passage.textContent = "The directory is empty."; return; }
  let end = 0;
  for (const s of spans.filter(Boolean).sort((a,b) => a.span[0] - b.span[0])) {
    const [first, last] = s.span;
    if (first < end || body.slice(first, last) !== s.value) continue;
    const mark = document.createElement("mark");
    mark.textContent = s.value;
    passage.append(body.slice(end, first), mark);
    end = last;
  }
  passage.append(body.slice(end));
}
function clearReply() {
  el("plan").textContent = "The next speech plan will appear here.";
  for (const key of ["request","query","read"]) el(key).textContent = "—";
  el("turn-status").textContent = "Awaiting input";
}
function choose() {
  document.dispatchEvent(new CustomEvent("duplex-control", {detail:{kind:"handbook", profile:menu.value}}));
}
menu.onchange = () => {
  preview(); clearReply();
  if (connected) { menu.disabled = true; el("handbook-state").textContent = "Applying handbook…"; choose(); }
  else el("handbook-state").textContent = "Selected for the next session.";
};
preview();
el("handbook-state").textContent = "Change editions to test whether the answer follows the source.";
document.addEventListener("duplex-opening", () => {
  clearReply(); preview(); menu.disabled = true;
});
document.addEventListener("duplex-started", () => { connected = true; applied = menu.options[0].value; choose(); });
document.addEventListener("duplex-closed", () => { connected=false; menu.disabled=false; el("handbook-state").textContent="Selected for the next session."; });
document.addEventListener("duplex-event", ({detail:e}) => {
  if (e.kind === "handbook") {
    applied = e.profile; menu.disabled = false; el("handbook-state").textContent = "Active for this session.";
  } else if (e.kind === "invalid_handbook") {
    menu.value = applied; menu.disabled = false; preview();
    el("handbook-state").textContent = "The previous edition remains active. Stop and restart to revisit an older revision.";
  } else if (e.kind === "onset" || e.kind === "interrupt") {
    el("turn-status").textContent = e.kind === "interrupt" ? "Interrupted" : "Input detected";
  } else if (e.kind === "lookup") {
    el("turn-status").textContent = "Searching handbook…";
  } else if (e.kind === "grounded") {
    const spans = e.field_evidence ? Object.values(e.field_evidence).filter(Boolean) : [e.evidence].filter(Boolean);
    const entry = menu.selectedOptions[0];
    if (entry.dataset.source === e.source && Number(entry.dataset.version) === e.version) preview(spans);
    el("plan").textContent = e.label;
    el("turn-status").textContent = "Speech plan";
    el("request").textContent = [e.site, e.day, e.field].join(" · ");
    el("query").textContent = e.query || "—";
    el("read").textContent = e.source ? [e.source + " · rev " + e.version,
      spans.length ? spans.map(s => "“" + s.value + "”").join(", ") : "No supporting span"].join(" · ") : "No source selected";
  }
});
