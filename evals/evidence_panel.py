"""Render matched spoken READ interventions using the current policy or a historical comparison checkout."""

import argparse
import hashlib
import json
import os
import random
import subprocess
import time
import wave
from pathlib import Path
from zipfile import is_zipfile

import torch

from src.admission import Admission

# Historical worktrees expose the policy under the original "fluffy" package.
if os.environ.get("FLUFFY_PANEL_LEGACY") == "1":
    from fluffy import codec as audio
    from fluffy import context, prepare, replay, stream
else:
    from src import codec as audio
    from src import context, prepare, replay, stream

PANEL = Path(__file__).resolve().parents[1] / "datasets/evidence-panel/panel.json"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def model_commit():
    # The GRU control imports its policy from a separate checkout.
    try:
        return subprocess.check_output(
            [
                "git",
                "-C",
                str(Path(replay.__file__).resolve().parent),
                "rev-parse",
                "HEAD",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (FileNotFoundError, subprocess.CalledProcessError):
        return None


class TimedStream(stream.Stream):
    first_visible = None

    def _context(self):
        ctx = super()._context()
        if ctx.working is not None and self.first_visible is None:
            self.first_visible = self.tick, time.perf_counter()
        return ctx


def oracle(stream, op, cmd, scene):
    # Supply a validated tool action. Selection quality is a separate B4 question.
    ledger = stream.ledger
    req = ledger.issue(op, stream.tick, scene)
    result = stream.execute_local(
        ledger.pack, cmd, req, stream.tick, 10000, stream.model.c.excerpt_bytes
    )
    arrived = time.perf_counter()
    if not ledger.complete(req, cmd, result, stream.tick):
        raise RuntimeError("Panel tool result was rejected")
    return arrived


@torch.inference_mode()
def render(model, codec, frames, case, passage, out, tail_ticks, paced):
    pack = context.Pack(
        {
            "scope": "panel",
            "documents": [
                {
                    "id": "handbook",
                    "title": "Handbook",
                    "version": 1,
                    "sections": {case["section"]: passage or "Withheld."},
                }
            ],
        }
    )
    stream = TimedStream(model, pack, context.Role(1, "", ""))
    device = model.book_offsets.device
    arrived = None
    misses = 0
    try:
        oracle(
            stream,
            1,
            {
                "op": "SEARCH",
                "scope": "panel",
                "query": "handbook",
                "filters": {},
                "limit": 1,
            },
            stream.ledger.scene,
        )
        stream.encoded = stream.publisher.encode(stream.ledger.scene)
        with codec.stream():
            silence = codec.model.encode(torch.zeros(1, 1, audio.FRAME, device=device))
        with codec.stream(), wave.open(str(out), "wb") as wav:
            wav.setparams((1, 2, audio.RATE, 0, "NONE", "PCM"))
            start = time.perf_counter()
            for tick in range(len(frames) + tail_ticks):
                if paced:
                    time.sleep(
                        max(
                            0,
                            start
                            + tick * audio.FRAME / audio.RATE
                            - time.perf_counter(),
                        )
                    )
                if tick == len(frames) and passage is not None:
                    arrived = oracle(
                        stream,
                        2,
                        {
                            "op": "READ",
                            "address": 0,
                            "section": case["section"],
                            "window": 1,
                        },
                        stream.encoded.scene,
                    )
                user = frames[tick] if tick < len(frames) else silence[0, :, 0]
                codes, active, _ = stream.step(user, dispatch=False)
                pcm = codec.model.decode(codes.unsqueeze(-1) if active else silence)
                pcm = (pcm.flatten() * 32768).clamp(-32768, 32767).short().cpu()
                if not active:
                    pcm.zero_()
                wav.writeframesraw(pcm.numpy().astype("<i2").tobytes())
                if (
                    paced
                    and time.perf_counter()
                    > start + (tick + 1) * audio.FRAME / audio.RATE
                ):
                    misses += 1
        visible = stream.first_visible
        if (visible is None) != (passage is None):
            raise RuntimeError("Unexpected visibility at end of replay")
        return {
            "read_arrival_tick": len(frames) if arrived is not None else None,
            "first_visible_tick": visible[0] if visible else None,
            "arrival_to_first_visible_ms": 1000 * (visible[1] - arrived)
            if visible
            else None,
            "paced_deadline_misses": misses if paced else None,
        }
    finally:
        stream.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--panel",
        type=Path,
        default=PANEL,
        help="Panel JSON with WAV paths relative to it",
    )
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--tail-ticks", type=int, default=50)
    p.add_argument("--paced", action="store_true")
    a = p.parse_args()
    if a.tail_ticks < 1:
        p.error("Provide a positive response window")
    cases = json.loads(a.panel.read_text())
    if not cases:
        raise ValueError("Empty evidence panel")
    admission = Admission()
    for case in cases:
        admission.source(
            a.panel.parent, case, {"panel"}, {"development", "evaluation", "test"}
        )
    model = replay.load_policy(a)
    codec = audio.MimiCodec(a.device)
    frames = {
        c["wav"]: prepare.encode(codec, a.panel.parent / c["wav"])[0].to(a.device)
        for c in cases
    }
    trials = [
        (c, text, fact) for c in cases for text, fact in [*c["variants"], (None, None)]
    ]
    random.Random(71).shuffle(trials)
    a.out.mkdir(parents=True, exist_ok=False)
    blind = a.out / "blind"
    blind.mkdir()
    report = {
        "checkpoint_sha256": digest(a.checkpoint),
        "panel_sha256": digest(a.panel),
        "target_voice": admission.voice,
        "device": a.device,
        "release": torch.load(
            a.checkpoint,
            weights_only=True,
            map_location="meta",
            mmap=is_zipfile(a.checkpoint),
        )["provenance"]["architecture"].removeprefix("fluffy-"),
        "model_git_commit": model_commit(),
        "paced": a.paced,
        "tail_ticks": a.tail_ticks,
        "trials": [],
    }
    for i, (case, text, fact) in enumerate(trials):
        clip = f"clip-{i:02d}.wav"
        result = render(
            model,
            codec,
            frames[case["wav"]],
            case,
            text,
            blind / clip,
            a.tail_ticks,
            a.paced,
        )
        report["trials"].append(
            {
                "clip": clip,
                "kind": case["kind"],
                "expected": fact,
                "prompt_sha256": digest(a.panel.parent / case["wav"]),
                "words": text,
                **result,
            }
        )
    (a.out / "report.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
