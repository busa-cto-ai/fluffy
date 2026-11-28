"""Single-user loopback trial. Every microphone session starts with empty evidence."""

import argparse
from pathlib import Path

import torch
from aiohttp import web

from experiments.phase_b.b2_duplex.code.server import make_app
from experiments.phase_b.b3_evidence.code.serve import ready_session

from .live_capture import LiveSession
from .session import Engine, Session
from .voice_lab import page, recording


def app(engine, traces, *, session_type=LiveSession):
    async def index(request):
        front = page(
            engine,
            replay=session_type is Session and request.query.get("view") == "replay",
            catalog_fn=session_type.catalog,
        )
        return web.Response(text=front, content_type="text/html")

    def configure(session, body):
        if body.get("kind") != "handbook":
            return {"kind": "invalid_handbook", "tick": session.tick}
        return session.select_handbook(body.get("profile"))

    application = make_app(
        engine,
        traces,
        session_factory=lambda e: ready_session(e, session_type),
        index_handler=index,
        control=configure,
    )
    application.router.add_get("/questions/{topic}.wav", recording)
    return application


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=9023)
    p.add_argument(
        "--model-dir", type=Path, help="Verified B4 inference weights directory"
    )
    p.add_argument("--traces", type=Path, default=Path("runs/b4-live"))
    p.add_argument(
        "--replay-timing",
        action="store_true",
        help="Use the published B4 onset timing to reproduce paced trials",
    )
    a = p.parse_args()
    torch.set_num_threads(2)
    web.run_app(
        app(
            Engine(model_dir=a.model_dir),
            a.traces,
            session_type=Session if a.replay_timing else LiveSession,
        ),
        host="127.0.0.1",
        port=a.port,
    )
