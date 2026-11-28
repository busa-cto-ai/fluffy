"""Render the shared local voice lab with controls and events for the loaded model."""

from html import escape
from pathlib import Path
from string import Template


def render(
    *,
    title,
    description,
    model,
    device,
    reader,
    question,
    input_help,
    handbook,
    editions,
    behavior,
    sample_url=None,
    question_controls="",
    handbook_facts="",
    source_details="",
):
    template = Template(Path(__file__).with_name("voice_lab.html").read_text())
    return template.substitute(
        title=escape(title),
        description=escape(description),
        model=escape(model),
        device="GPU" if device.startswith("cuda") else "CPU",
        reader=escape(reader[:12]),
        question=escape(question),
        input_help=escape(input_help),
        handbook=escape(handbook),
        editions=editions,
        behavior=behavior.read_text(),
        question_controls=question_controls,
        handbook_facts=handbook_facts,
        source_details=source_details,
        sample=(
            f'<button id="sample" class="secondary" data-url="{escape(sample_url)}">Run recorded question</button>'
            if sample_url
            else ""
        ),
    )
