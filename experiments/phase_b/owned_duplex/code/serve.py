"""Serve the project's speech policy on a local full-duplex microphone WebSocket."""

import argparse
import asyncio
import hashlib
import json
import struct
from pathlib import Path

import numpy as np
import torch
from aiohttp import web

from experiments.phase_a.tool_replay.code.run import PACK

from .model import FRAME
from .replay import CHECKPOINT
from .session import Session, load

HERE = Path(__file__).resolve().parent


def app(checkpoint, pack_path=PACK):
    torch.set_num_threads(1)
    model, bank, _ = load(checkpoint)
    pack = json.loads(pack_path.read_text())
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    print(f"Project-owned CPU speech policy {digest}", flush=True)

    async def index(_):
        return web.FileResponse(HERE / "index.html")

    async def worklet(_):
        return web.FileResponse(
            HERE / "audio.js", headers={"Content-Type": "application/javascript"}
        )

    async def chat(request):
        ws = web.WebSocketResponse(max_msg_size=FRAME * 2 + 64)
        await ws.prepare(request)
        session = Session(model, bank, pack)
        try:
            await ws.send_json(
                {"checkpoint": digest, "sample_rate": 24000, "frame_samples": FRAME}
            )
            async for msg in ws:
                if msg.type != web.WSMsgType.BINARY or len(msg.data) != FRAME * 2:
                    await ws.close(code=1003, message=b"expected one mono PCM16 frame")
                    break
                pcm = torch.from_numpy(np.frombuffer(msg.data, dtype="<i2").copy())
                prior = len(session.events)
                output, _ = session.step(pcm)
                await ws.send_bytes(
                    struct.pack("<II", session.tick, session.epoch)
                    + output.numpy().astype("<i2").tobytes()
                )
                for event in session.events[prior:]:
                    await ws.send_json(event)
                # Transfer history to the client. The running session needs only current state.
                session.events.clear()
        finally:
            await asyncio.to_thread(session.close)
        return ws

    result = web.Application()
    result.add_routes(
        [web.get("/", index), web.get("/audio.js", worklet), web.get("/api/chat", chat)]
    )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    p.add_argument("--pack", type=Path, default=PACK)
    p.add_argument("--port", type=int, default=9000)
    args = p.parse_args()
    web.run_app(app(args.checkpoint, args.pack), host="127.0.0.1", port=args.port)
