"""Collect locally confirmed English development takes, with one immutable take per caller and task."""

import argparse
import hashlib
import json
import re
import tempfile
import wave
from pathlib import Path

import numpy as np
from aiohttp import web

from src.admission import file_hash

from .corpus import WORK, write_json

HERE = Path(__file__).parent
DIRECTORY = WORK / "recorded-fields/callers"
RATE = 24000
# The intended service and field are score keys. Only the prompt and ID go to the browser.
TASKS = {
    "first": (
        "opening",
        None,
        "Find out the earliest time you can visit your local office. Ask in your own words.",
    ),
    "last": (
        "closing",
        None,
        "You may arrive late. Ask only for the time the local office closes.",
    ),
    "schedule": (
        "hours",
        None,
        "You are planning a visit to your local office. Find out both ends of its daily schedule.",
    ),
    "library": (
        "opening",
        2,
        "Ask when the library opens. Mention the library so the receptionist can find it.",
    ),
    "clinic": (
        "closing",
        1,
        "Ask when the clinic closes. Mention the clinic in your question.",
    ),
    "change": (
        "closing",
        None,
        "Start asking when the office opens. Pause, then correct yourself and ask only when it closes. Keep this in one recording.",
    ),
    "introduction": (
        "hours",
        None,
        "Briefly greet the receptionist, pause naturally, then ask for the full office hours. Use no personal details.",
    ),
    "goodbye": (
        "social",
        None,
        "Thank the receptionist and end the call in your own words.",
    ),
}


def validate_caller(value):
    if not re.fullmatch(r"[a-f0-9]{16}", value):
        raise ValueError("Invalid caller code")
    return value


def submit(root, caller, task, data):
    validate_caller(caller)
    if task not in TASKS or len(data) % 2 or not RATE <= len(data) <= RATE * 2 * 30:
        raise ValueError("Record between half a second and 30 seconds for this task")
    pcm = np.frombuffer(data, dtype="<i2")
    if np.max(np.abs(pcm.astype(np.int32))) < 64:
        raise ValueError("No microphone signal detected; please record again")
    dest = root / caller / task
    digest = hashlib.sha256(data).hexdigest()
    parent = dest.parent
    parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=parent) as tmp:
        staging = Path(tmp) / "take"
        staging.mkdir()
        wav = staging / "caller.wav"
        with wave.open(str(wav), "wb") as out:
            out.setparams((1, 2, RATE, 0, "NONE", "PCM"))
            out.writeframes(bytes(2 * 3840) + data + bytes(2 * 12000))
        field, site, prompt = TASKS[task]
        record = {
            "speaker": caller,
            "task": task,
            "field": field,
            "site": site,
            "prompt": prompt,
            "split": "development",
            "role": "caller",
            "language": "en",
            "source": "local-microphone",
            "confirmation": "Speaker previewed or accepted this English take for local evaluation.",
            "sample_rate": RATE,
            "native_samples": len(pcm),
            "native_pcm_sha256": digest,
            "wav": "caller.wav",
            "wav_sha256": file_hash(wav),
        }
        write_json(staging / "record.json", record)
        try:
            staging.rename(dest)
        except OSError:
            if not (dest / "record.json").is_file():
                raise
            saved = json.loads((dest / "record.json").read_text())
            if saved != record or file_hash(dest / "caller.wav") != saved["wav_sha256"]:
                raise FileExistsError(
                    "This task already has a different saved take"
                ) from None
    return record


def app(root):
    async def index(request):
        return web.FileResponse(HERE / "caller_recording.html")

    async def worklet(request):
        return web.FileResponse(HERE / "caller_worklet.js")

    async def panel(request):
        try:
            caller = validate_caller(request.match_info["caller"])
        except ValueError as exc:
            raise web.HTTPBadRequest(text=str(exc)) from exc
        order = sorted(
            TASKS, key=lambda t: hashlib.sha256(f"{caller}/{t}".encode()).digest()
        )
        return web.json_response(
            [
                {
                    "id": t,
                    "prompt": TASKS[t][2],
                    "saved": (root / caller / t / "record.json").exists(),
                }
                for t in order
            ],
            headers={"Cache-Control": "no-store"},
        )

    async def take(request):
        if (
            request.headers.get("Origin") != f"{request.scheme}://{request.host}"
            or request.content_type != "application/octet-stream"
        ):
            raise web.HTTPForbidden(text="Use the local recording page")
        try:
            record = submit(
                root,
                request.match_info["caller"],
                request.match_info["task"],
                await request.read(),
            )
        except ValueError as exc:
            raise web.HTTPBadRequest(text=str(exc)) from exc
        except FileExistsError as exc:
            raise web.HTTPConflict(text=str(exc)) from exc
        return web.json_response({"saved": True, "audio": record["wav_sha256"]})

    server = web.Application(client_max_size=RATE * 2 * 30 + 1)
    server.router.add_get("/", index)
    server.router.add_get("/caller_worklet.js", worklet)
    server.router.add_get("/panel/{caller}", panel)
    server.router.add_post("/take/{caller}/{task}", take)
    return server


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=DIRECTORY)
    p.add_argument("--port", type=int, default=9047)
    a = p.parse_args()
    web.run_app(app(a.root), host="127.0.0.1", port=a.port, access_log=None)
