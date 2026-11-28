"""Loopback B2 microphone server. Save rendered speaker samples and timing, not the microphone."""

import argparse
import json
import struct
import time
import uuid
import wave
from pathlib import Path

import numpy as np
import torch
from aiohttp import WSMsgType, web

from src.codec import FRAME, RATE

from .session import AUDIBLE, PLAYOUT_TICKS, REVIEWED, Engine, Session

HERE = Path(__file__).resolve().parent
HEADER = struct.Struct("<6I")


class Trace:
    def __init__(self, root, engine):
        self.path = root / uuid.uuid4().hex
        self.path.mkdir(parents=True)
        self.wav = wave.open(str(self.path / "playout.wav"), "wb")  # noqa: SIM115 - finalized on websocket close
        self.wav.setparams((1, 2, RATE, 0, "NONE", "PCM"))
        self.events = []
        self.frames = []
        self.listener_hash = engine.listener_hash
        self.checkpoints = getattr(engine, "checkpoints", {})

    def add(self, header, played, events, ms, rms):
        tick, clock, epoch, misses, missing, late = header
        audible = np.flatnonzero(abs(played.astype(np.int32)) > AUDIBLE)
        self.wav.writeframes(played.tobytes())
        self.frames.append(
            {
                "tick": tick,
                "capture_clock": clock,
                "played_epoch": epoch,
                "first": int(audible[0]) if audible.size else None,
                "last": int(audible[-1]) if audible.size else None,
                "playout_misses": misses,
                "missing_mic_samples": missing,
                "late_packets": late,
                "compute_ms": round(ms, 2),
                "mic_rms": round(rms, 5),
            }
        )
        self.events.extend(events)

    def finish(self, hardware, stopped):
        self.wav.close()
        last = self.frames[-1] if self.frames else {}
        cuts = []
        with wave.open(str(self.path / "playout.wav")) as w:
            pcm = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2")
        for e in self.events:
            if e["kind"] != "interrupt":
                continue
            sounding = [
                f
                for f in self.frames
                if f["played_epoch"] == e["old_epoch"] and f["last"] is not None
            ]
            if not sounding:
                cuts.append({"old_epoch": e["old_epoch"], "audible_overlap": False})
                continue
            end = sounding[-1]["tick"] * FRAME + sounding[-1]["last"]
            onset = e["sample"]
            lo = max(0, onset - RATE // 40)
            hi = min(len(pcm), onset + RATE // 40)
            overlap = any(
                f["played_epoch"] == e["old_epoch"]
                and (
                    np.abs(
                        pcm[
                            max(lo, f["tick"] * FRAME) : min(
                                hi, (f["tick"] + 1) * FRAME
                            )
                        ].astype(np.int32)
                    )
                    > AUDIBLE
                ).any()
                for f in self.frames[lo // FRAME : (hi + FRAME - 1) // FRAME]
            )
            cuts.append(
                {
                    "old_epoch": e["old_epoch"],
                    "onset_sample": onset,
                    "last_audible_sample": end,
                    "audible_overlap": overlap,
                    "stop_ms": round((end - onset) * 1000 / RATE, 2),
                }
            )
        summary = {
            "session": self.path.name,
            "speech_sha256": self.checkpoints.get("voice", REVIEWED),
            "listener_sha256": self.listener_hash,
            **({"grounding_checkpoints": self.checkpoints} if self.checkpoints else {}),
            "stopped_by_client": stopped,
            "frames": len(self.frames),
            "capture_contiguous": bool(self.frames)
            and all(f["capture_clock"] == i * FRAME for i, f in enumerate(self.frames)),
            "missing_mic_samples": last.get("missing_mic_samples"),
            "playout_misses": last.get("playout_misses"),
            "late_packets": last.get("late_packets"),
            "compute_over_80ms": sum(f["compute_ms"] > 80 for f in self.frames),
            "corrections": cuts,
            "audio_device": hardware,
        }
        (self.path / "trace.json").write_text(
            json.dumps(
                {"summary": summary, "events": self.events, "frames": self.frames}
            )
            + "\n"
        )
        return summary


def make_app(
    engine, root, *, session_factory=Session, index_handler=None, control=None
):
    busy = False

    async def chat(request):
        nonlocal busy
        if busy:
            raise web.HTTPConflict(text="A microphone session is already running")
        busy = True
        session = trace = None
        hardware = {}
        stopped = False
        ws = web.WebSocketResponse(max_msg_size=HEADER.size + 4 * FRAME)
        try:
            await ws.prepare(request)
            session = session_factory(engine)
            trace = Trace(root, engine)
            step_capture = getattr(session, "step_capture", None)
            await ws.send_json(
                {
                    "kind": "ready",
                    "session": trace.path.name,
                    "sha256": trace.checkpoints.get("voice", REVIEWED),
                    "frame": FRAME,
                    "rate": RATE,
                    "delay": PLAYOUT_TICKS,
                    "device": engine.device,
                }
            )
            async for msg in ws:
                if msg.type == WSMsgType.TEXT:
                    body = json.loads(msg.data)
                    if control is not None and body.get("kind") != "stop":
                        event = control(session, body)
                        trace.events.append(event)
                        await ws.send_json(event)
                        continue
                    if body.get("kind") != "stop":
                        raise ValueError("Unexpected control message")
                    hardware = {
                        k: body.get(k)
                        for k in ("baseLatency", "outputLatency", "echoCancellation")
                    }
                    stopped = True
                    break
                if (
                    msg.type != WSMsgType.BINARY
                    or len(msg.data) != HEADER.size + 4 * FRAME
                ):
                    raise ValueError("Expected capture and rendered PCM")
                header = HEADER.unpack_from(msg.data)
                if header[0] != session.tick:
                    raise ValueError("Capture sequence discontinuity")
                mic, played = np.frombuffer(
                    msg.data, dtype="<i2", offset=HEADER.size
                ).reshape(2, FRAME)
                start = time.perf_counter()
                if step_capture is None:
                    epoch, out, events = session.step(mic)
                else:
                    epoch, out, events = step_capture(mic, played)
                ms = (time.perf_counter() - start) * 1000
                trace.add(
                    header,
                    played,
                    events,
                    ms,
                    float(np.sqrt(np.mean(mic.astype(float) ** 2))) / 32768,
                )
                await ws.send_bytes(
                    struct.pack("<II", header[0], epoch) + out.tobytes()
                )
                for e in events:
                    await ws.send_json(e)
        finally:
            busy = False
            if session:
                session.close()
            if trace:
                summary = trace.finish(hardware, stopped)
                if stopped and not ws.closed:
                    await ws.send_json({"kind": "finished", **summary})
        return ws

    async def index(_):
        return web.FileResponse(HERE / "index.html")

    async def audio(_):
        return web.FileResponse(
            HERE / "audio.js", headers={"Content-Type": "application/javascript"}
        )

    async def client(_):
        return web.FileResponse(
            HERE / "duplex-client.js", headers={"Content-Type": "application/javascript"}
        )

    app = web.Application()
    app.add_routes(
        [
            web.get("/", index_handler or index),
            web.get("/audio.js", audio),
            web.get("/duplex-client.js", client),
            web.get("/chat", chat),
        ]
    )
    return app


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--listener", type=Path, default=Path("runs/b2-duplex-01/listener.pt")
    )
    p.add_argument(
        "--speech", type=Path, default=Path("runs/content-speech-connected-01/model.pt")
    )
    p.add_argument("--traces", type=Path, default=Path("runs/b2-live"))
    p.add_argument("--port", type=int, default=9015)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    engine = Engine(a.listener, a.speech, a.device)
    # Initialize the GPU kernels and codec before the browser starts its clock.
    warm = Session(engine)
    try:
        for _ in range(3):
            warm.step(np.zeros(FRAME, dtype="<i2"))
        reply = engine.reply("red")
        for _ in range(8):
            next(reply)
            warm.step(np.zeros(FRAME, dtype="<i2"))
        reply.close()
        with torch.inference_mode():
            for length in (8, 16, 24):
                example = torch.zeros(
                    1,
                    length,
                    engine.listener.project[0].normalized_shape[0],
                    device=a.device,
                )
                engine.listener(example, torch.tensor([length], device=a.device))
        if a.device == "cuda":
            torch.cuda.synchronize()
    finally:
        warm.close()
    web.run_app(make_app(engine, a.traces), host="127.0.0.1", port=a.port)
