"""Single-user loopback trial. Every microphone session starts with empty evidence."""

import argparse
from pathlib import Path

import torch
from aiohttp import web

from experiments.phase_b.b2_duplex.code.server import HERE, make_app
from experiments.phase_b.b3_evidence.code.serve import ready_session

from .runtime import PROFILES, Retrieval
from .session import Engine, Session


def app(engine, traces):
    async def index(request):
        page = (
            (HERE / "index.html")
            .read_text()
            .replace("Fluffy · Duplex speech trial", "Fluffy · Handbook retrieval")
        )
        controls = (Path(__file__).with_name("controls.html")).read_text()
        return web.Response(
            text=page[: page.index("<h1>")]
            + controls
            + page[page.index('<button id="toggle">') :],
            content_type="text/html",
        )

    def configure(session, body):
        name = body.get("profile")
        if body.get("kind") != "handbook" or name not in PROFILES or session.started:
            return {"kind": "invalid_handbook", "tick": session.tick}
        # Select an immutable backend before the first user onset.
        session.tools.close()
        session.tools = Retrieval(engine, name)
        return {"kind": "handbook", "profile": name, "tick": session.tick}

    return make_app(
        engine,
        traces,
        session_factory=lambda e: ready_session(e, Session),
        index_handler=index,
        control=configure,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=9023)
    p.add_argument("--traces", type=Path, default=Path("runs/b4-live"))
    a = p.parse_args()
    torch.set_num_threads(2)
    web.run_app(app(Engine(), a.traces), host="127.0.0.1", port=a.port)
