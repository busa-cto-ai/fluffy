"""Local microphone evaluation. Replay one recording through both saved policies."""

import argparse
import asyncio
import json
import os
from pathlib import Path
from uuid import UUID, uuid4

import numpy as np
import torch
from aiohttp import web

from experiments.phase_b.owned_duplex.code.model import FRAME, RATE

from .panel import ROOT, SPEC, Case, Comparison, summary

HERE = Path(__file__).resolve().parent
WORKLET = ROOT.parent / "owned_duplex/code/audio.js"
MAX_SECONDS = 8


def app(results, source):
    torch.set_num_threads(1)
    comparison = Comparison()
    prompts = SPEC["human"]
    lock = asyncio.Lock()

    def folder(request):
        try:
            token = UUID(request.match_info["token"])
        except ValueError as exc:
            raise web.HTTPNotFound() from exc
        return results / f"{source}-{token.hex}"

    def check_origin(request):
        if request.headers.get("Origin") not in (
            None,
            f"{request.scheme}://{request.host}",
        ):
            raise web.HTTPForbidden()

    def save(path, report):
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(report, indent=2) + "\n")
        os.replace(tmp, path)

    async def index(_):
        return web.FileResponse(HERE / "index.html")

    async def worklet(_):
        return web.FileResponse(
            WORKLET, headers={"Content-Type": "application/javascript"}
        )

    async def start(request):
        check_origin(request)
        token = uuid4()
        run = results / f"{source}-{token.hex}"
        run.mkdir(parents=True)
        save(
            run / "report.json",
            {
                "source": source,
                "checkpoints": comparison.digests,
                "rows": [],
                "summary": {},
                "complete": False,
            },
        )
        return web.json_response(
            {
                "token": token.hex,
                "prompts": [{"id": i, "text": text} for i, text, _, _ in prompts],
            }
        )

    async def report(request):
        path = folder(request) / "report.json"
        if not path.is_file():
            raise web.HTTPNotFound()
        return web.FileResponse(path)

    async def score(request):
        check_origin(request)
        path = folder(request) / "report.json"
        if not path.is_file():
            raise web.HTTPNotFound()
        raw = await request.read()
        if not (
            FRAME * 2 <= len(raw) <= MAX_SECONDS * RATE * 2
            and len(raw) % (FRAME * 2) == 0
        ):
            raise web.HTTPBadRequest(
                text="Expected up to eight seconds of 24 kHz mono PCM16 in whole frames."
            )
        pcm = np.frombuffer(raw, dtype="<i2")
        level = np.sqrt(np.mean(pcm.astype(float).reshape(-1, FRAME) ** 2, axis=1))
        if np.count_nonzero(level > 90) < 3:
            raise web.HTTPBadRequest(
                text="Too little audible input. Check the microphone and try this prompt again."
            )
        async with lock:
            record = json.loads(path.read_text())
            n = len(record["rows"])
            if n >= len(prompts) or prompts[n][0] != request.match_info["case"]:
                raise web.HTTPConflict(
                    text="This prompt is already scored or out of order."
                )
            name, _, target, category = prompts[n]
            arms = await asyncio.to_thread(
                comparison.trial, Case(name, category, target, pcm)
            )
            record["rows"].append(
                {
                    "case": name,
                    "category": category,
                    "target": target,
                    "frames": len(level),
                    "arms": arms,
                }
            )
            record["summary"] = summary(record["rows"])
            record["complete"] = len(record["rows"]) == len(prompts)
            save(path, record)
        return web.json_response({"arms": arms, "complete": record["complete"]})

    result = web.Application(client_max_size=MAX_SECONDS * RATE * 2 + 1)
    result.add_routes(
        [
            web.get("/", index),
            web.get("/audio.js", worklet),
            web.post("/api/start", start),
            web.post("/api/{token}/score/{case}", score),
            web.get("/api/{token}/report", report),
        ]
    )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--port", type=int, default=9002)
    p.add_argument("--results", type=Path, default=ROOT / "results")
    p.add_argument(
        "--source", choices=("operator", "synthetic-browser"), default="operator"
    )
    args = p.parse_args()
    web.run_app(app(args.results, args.source), host="127.0.0.1", port=args.port)
