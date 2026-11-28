"""Browser-only B4 prompts, recorded microphone inputs and handbook descriptions."""

from html import escape
from pathlib import Path

from aiohttp import web

from experiments.phase_b.b2_duplex.code.voice_lab import render

from .runtime import guided_catalog

ROOT = Path(__file__).resolve().parents[1]
PANEL = ROOT.parents[2] / "datasets/evidence-panel"
PROMPTS = {
    "hours": (
        "Office hours",
        "What time does the office open?",
        ROOT / "data/guided/hours.wav",
    ),
    "badge": (
        "Badge pickup",
        "Where do I go to collect my badge?",
        PANEL / "pickup.wav",
    ),
    "light": (
        "Light color",
        "What color light should I follow?",
        ROOT / "data/guided/light-follow.wav",
    ),
}
EDITIONS = {
    "standard": (
        "Standard handbook",
        "Ask a question to see the passage B4 reads.",
    ),
    "alternate": (
        "Updated handbook",
        "Ask the same question to hear the updated answer.",
    ),
    "empty": ("Empty handbook", "There are no facts to look up."),
}
REPLAY_EDITIONS = {
    "reversed": (
        "Reversed search results",
        "This uses the original visitor facts. B4 receives the search results in reverse order.",
    ),
    "archive-only": (
        "Archive only",
        "Only archived editions are available. Ask a question to test whether B4 declines.",
    ),
}


def handbook_facts(editions, catalog_fn):
    groups = []
    for name in editions:
        rows = []
        edition = (
            "Archived handbook edition"
            if name == "archive-only"
            else "Current handbook edition"
        )
        for doc in catalog_fn(name).docs.values():
            if doc["preview"] != edition:
                continue
            rows.extend(f"<li>{escape(fact)}</li>" for fact in doc["sections"].values())
        body = (
            f'<ul class="source-list">{"".join(rows)}</ul>'
            if rows
            else "<p>No facts in this handbook.</p>"
        )
        groups.append(
            f'<div data-facts="{name}" {"" if name == "standard" else "hidden"}>{body}</div>'
        )
    return (
        '<details id="facts" open><summary>Facts in this handbook</summary>'
        + "".join(groups)
        + "</details>"
    )


def page(engine, *, replay=False, catalog_fn=guided_catalog):
    handbooks = EDITIONS | REPLAY_EDITIONS if replay else EDITIONS
    choices = "".join(
        f'<label><input type="radio" class="sr" name="topic" value="{key}" '
        f'data-question="{escape(question)}" {"checked" if key == "hours" else ""}>'
        f"<span>{escape(label)}</span></label>"
        for key, (label, question, _) in PROMPTS.items()
    )
    editions = "".join(
        f'<option value="{key}" data-description="{escape(description)}">{escape(label)}</option>'
        for key, (label, description) in handbooks.items()
    )
    return render(
        title="B4 handbook assistant",
        description="Ask about office hours, badge pickup or which light to follow.",
        model="B4",
        device=engine.device,
        reader=engine.checkpoints["reader"],
        question=PROMPTS["hours"][1],
        input_help="Say the question as written, or play its recording.",
        handbook="Visitor handbook",
        handbook_facts=handbook_facts(handbooks, catalog_fn),
        editions=editions,
        sample_url="/questions/hours.wav",
        behavior=Path(__file__).with_suffix(".js"),
        question_controls=f'<fieldset class="topic-list"><legend>Choose a question</legend>{choices}</fieldset>',
        source_details=(
            '<details id="hits-panel" hidden><summary id="hits-title">Search results</summary>'
            '<ol id="candidates" start="0" class="source-list"></ol></details>'
            '<p class="hint" id="next-turn">With the microphone on, interrupt the answer with '
            "“Where do I go to collect my badge?”</p>"
        ),
    )


async def recording(request):
    prompt = PROMPTS.get(request.match_info["topic"])
    if prompt is None:
        raise web.HTTPNotFound()
    return web.FileResponse(prompt[2], headers={"Content-Type": "audio/wav"})
