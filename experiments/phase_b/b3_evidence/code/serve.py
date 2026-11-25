"""Loopback live evidence session on the verified B2 WebSocket and AudioWorklet."""

import argparse
from pathlib import Path

import numpy as np
import torch
from aiohttp import web

from experiments.phase_b.b2_duplex.code.server import HERE as DUPLEX
from experiments.phase_b.b2_duplex.code.server import make_app
from src.codec import FRAME

from .session import Engine, Session

HERE = Path(__file__).resolve().parent


def control(session, body):
    if body.get("kind") != "supply":
        raise ValueError("Unexpected control message")
    try:
        revision = session.supply(body.get("texts"))
    except ValueError as exc:
        return {"kind": "invalid_note", "message": str(exc), "tick": session.tick}
    return {
        "kind": "supplied",
        "revision": revision,
        "texts": body["texts"],
        "tick": session.tick,
    }


def ready_session(engine, session_type=Session):
    # The first codec tick after idle can exceed the playout budget. Warm a
    # disposable stream before advertising readiness, then reset all turn state.
    warm = Session(engine)
    try:
        warm.supply(["The office opens on Fridays at seven."])
        warm.notes.future.result()
        quiet = np.zeros(FRAME, dtype="<i2")
        warm.step(quiet)
        with torch.inference_mode():
            for length in (8, 16, 24, 32):
                seq = torch.zeros(1, length, 1024, device=engine.device)
                n = torch.tensor([length], device=engine.device)
                engine.questions(seq, n)
                engine.listener(seq, n)
                if engine.temporal_route:
                    engine.route(seq, n)
            for label in ("east", "blue"):
                warm.stream = engine.say_fact(label)
                for _ in range(8):
                    warm.step(quiet)
                if warm.stream is not None:
                    warm.stream.close()
                    warm.stream = None
    finally:
        warm.close()
    return session_type(engine)


def app(engine, root):
    async def index(_):
        html = (DUPLEX / "index.html").read_text()
        start = html.index("<h1>")
        end = html.index('<button id="toggle">', start)
        html = html[:start] + (HERE / "controls.html").read_text() + html[end:]
        return web.Response(
            text=html.replace(
                "Fluffy · Duplex speech trial", "Fluffy · Supplied evidence"
            ),
            content_type="text/html",
        )

    return make_app(
        engine,
        root,
        session_factory=ready_session,
        index_handler=index,
        control=control,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--audio", type=Path, default=Path("runs/b3-audio-01"))
    p.add_argument("--reader", type=Path, default=Path("runs/b3-averaged/reader.pt"))
    p.add_argument(
        "--route", type=Path, default=Path("runs/b3-router-temporal/route.pt")
    )
    p.add_argument("--voice", type=Path, default=Path("runs/b3-phrase-voice/model.pt"))
    p.add_argument("--port", type=int, default=9021)
    p.add_argument("--traces", type=Path, default=Path("runs/b3-live-qualified"))
    a = p.parse_args()
    torch.set_num_threads(2)
    engine = Engine(a.reader, a.audio, "cuda", a.voice, a.route)
    web.run_app(app(engine, a.traces), host="127.0.0.1", port=a.port)
