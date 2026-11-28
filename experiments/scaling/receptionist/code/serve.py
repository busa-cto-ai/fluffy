"""Serve a local development handbook, replace its revision or withhold evidence."""

import argparse
from html import escape
from pathlib import Path

import numpy as np
import torch
from aiohttp import web

from experiments.phase_b.b2_duplex.code.server import HERE, make_app
from src.codec import FRAME

from .bundle import add_model_arguments, load
from .passage_context import live_context_profiles
from .retrieval import catalogue
from .session import Session
from .voice_text import UNKNOWN


def app(engine, traces, *, passage_context=False, endpoint_grace_ticks=0):
    if passage_context:
        packs = {name: pack for name, (pack, _) in live_context_profiles().items()}
        labels = (
            "Current rules at the end",
            "Only superseded rules",
            "Restored current rules at the beginning",
        )
        instructions = "Ask when the office opens on Monday. Repeat the question after choosing each successive handbook revision."
    else:
        packs = {
            name: catalogue("development", 0, revision, condition=condition)[0]
            for name, revision, condition in (
                ("current", 1, "current"),
                ("revised", 2, "current"),
                ("empty", 1, "empty"),
            )
        }
        labels = ("Current schedule", "Revised schedule", "Empty")
        instructions = "Ask when the office opens on Monday. During the answer, ask which room to visit on Tuesday. You can also repeat a question after switching the handbook."
        if getattr(engine, "completion", None) is not None:
            instructions = "In your own words, ask which room to visit at the office on Monday. Speak at your usual pace. While the answer is playing, ask about Friday’s room. Stop after the second answer finishes."
    return handbook_app(
        engine, traces, packs, labels, instructions, endpoint_grace_ticks
    )


def handbook_app(engine, traces, packs, labels, instructions, endpoint_grace_ticks):
    template = (HERE / "index.html").read_text()
    options = "".join(
        f'<option value="{escape(k)}">{escape(label)}</option>'
        for k, label in zip(packs, labels, strict=True)
    )
    controls = (
        Path(__file__)
        .with_name("controls.html")
        .read_text()
        .replace("<!-- instructions -->", escape(instructions))
        .replace("<!-- profiles -->", options)
    )
    front = (
        template[: template.index("<h1>")]
        + controls
        + template[template.index('<button id="toggle">') :]
    )
    front = front.replace("Fluffy · Duplex speech trial", "Fluffy · Receptionist study")
    return serve_handbooks(engine, traces, packs, front, endpoint_grace_ticks)


def serve_handbooks(engine, traces, packs, front, endpoint_grace_ticks):
    from .schedule_gate import ScheduleSession

    session_type = (
        ScheduleSession
        if getattr(engine, "schedule_gate", None) is not None
        else Session
    )
    initial = next(iter(packs.values()))
    if any(pack.scope != initial.scope for pack in packs.values()):
        raise ValueError(
            "All profiles in one microphone session must share its handbook scope"
        )

    async def index(_):
        return web.Response(text=front, content_type="text/html")

    def select(scene, body):
        name = body.get("profile")
        if body.get("kind") != "handbook" or name not in packs:
            return {"kind": "invalid_handbook", "tick": scene.tick}
        try:
            scene.replace_pack(packs[name])
        except ValueError as exc:
            return {"kind": "invalid_handbook", "reason": str(exc), "tick": scene.tick}
        return {
            "kind": "handbook",
            "profile": name,
            "revision": scene.revision,
            "tick": scene.tick,
        }

    def ready(e):
        warm = session_type(e, initial, endpoint_grace_ticks=endpoint_grace_ticks)
        try:
            quiet = np.zeros(FRAME, dtype="<i2")
            warm.step(quiet)
            warm.stream = e.speaker.chunks(UNKNOWN)
            for _ in range(6):
                warm.step(quiet)
            # Warm the actual background thread separately from the audio clock.
            doc = next(iter(initial.docs.values()))
            warm.worker.submit(
                e.text.encode, doc["sections"]["entry"], doc["title"], "entry"
            ).result()
        finally:
            warm.close()
        return session_type(e, initial, endpoint_grace_ticks=endpoint_grace_ticks)

    return make_app(
        engine, traces, session_factory=ready, index_handler=index, control=select
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    add_model_arguments(p)
    p.add_argument("--port", type=int, default=9031)
    p.add_argument("--traces", type=Path, required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument(
        "--whole-schedule-voice",
        action="store_true",
        help="Prepare a two-field spoken answer in a single voice-model pass.",
    )
    p.add_argument(
        "--schedule-gate",
        type=Path,
        help="Optional speech-conditioned gate before handbook lookup.",
    )
    p.add_argument(
        "--endpoint-grace-ticks",
        type=int,
        default=0,
        help="Additional 80 ms quiet frames before finalizing a caller turn",
    )
    p.add_argument(
        "--passage-context",
        action="store_true",
        help="Serve the long-handbook revision study in its own session scope",
    )
    a = p.parse_args()
    torch.set_num_threads(2)
    engine, _ = load(a, require_voice=True)
    engine.whole_schedule_voice = a.whole_schedule_voice
    if a.schedule_gate:
        from .schedule_gate import enable

        enable(engine, a.schedule_gate)
    web.run_app(
        app(
            engine,
            a.traces,
            passage_context=a.passage_context,
            endpoint_grace_ticks=a.endpoint_grace_ticks,
        ),
        host="127.0.0.1",
        port=a.port,
    )
