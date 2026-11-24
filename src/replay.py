"""Replay a WAV through frozen Mimi, a remote policy checkpoint and an async tool worker."""

import argparse
import json
import time
import wave
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from .admission import Admission
from .codec import FRAME, RATE, MimiCodec
from .context import Pack, Role
from .evidence import ENCODER_ID
from .model import Config, Policy
from .runs import new_run_path
from .stream import Stream


@torch.inference_mode()
def load_policy(args):
    torch.manual_seed(71)
    torch.set_num_threads(2)
    if args.checkpoint:
        ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        if (
            ckpt["provenance"].get("architecture") != "fluffy-0.3"
            or ckpt["provenance"].get("evidence_encoder") != ENCODER_ID
        ):
            raise ValueError("Expected a Fluffy 0.3 checkpoint")
        model = Policy(Config(**ckpt["provenance"]["config"]))
        model.load_state_dict(ckpt["policy"])
    else:
        model = Policy(Config())
    return model.eval().to(args.device)


@torch.inference_mode()
def replay(args):
    admission = Admission()
    admission.replay_context(args.pack, args.role, args.concepts)
    admission.prompt(args.input, {"train", "development", "evaluation", "test"})
    model = load_policy(args)
    return replay_session(args, model, MimiCodec(args.device))


@torch.inference_mode()
def replay_session(args, model, codec):
    stream = Stream(
        model,
        Pack(json.loads(args.pack.read_text())),
        Role(1, args.role, args.concepts),
    )
    try:
        with codec.stream():
            silence_codes = codec.model.encode(
                torch.zeros(1, 1, FRAME, device=args.device)
            )
        with (
            wave.open(str(args.input)) as src,
            wave.open(str(args.out / "output.wav"), "wb") as dst,
            codec.stream(),
        ):
            if src.getparams()[:3] != (1, 2, RATE):
                raise ValueError("Expected mono PCM16 at 24 kHz")
            dst.setparams((1, 2, RATE, 0, "NONE", "PCM"))
            last = 0
            times = []
            voiced_ticks = []
            deadline_misses = 0
            start = time.monotonic()
            while data := src.readframes(FRAME):
                tick = stream.tick
                if args.paced:
                    time.sleep(max(0, start + tick * FRAME / RATE - time.monotonic()))
                begin = time.monotonic()
                x = (
                    np.frombuffer(data.ljust(2 * FRAME, b"\0"), dtype="<i2").astype(
                        "float32"
                    )
                    / 32768
                )
                user = codec.model.encode(
                    torch.from_numpy(x)[None, None].to(args.device)
                )
                revision = tick in args.revision_tick
                codes, active, _ = stream.step(
                    user[0, :, 0],
                    revision,
                    dispatch=not getattr(args, "no_tools", False),
                )
                if active:
                    voiced_ticks.append(tick)
                audio = codec.model.decode(
                    codes[:, :, None] if active else silence_codes
                )
                pcm = (
                    (audio.flatten().float() * 32768).clamp(-32768, 32767).short().cpu()
                )
                if not active:
                    pcm.zero_()
                    if last:
                        pcm[:120] = torch.linspace(last, 0, 120).short()
                last = int(pcm[-1])
                dst.writeframesraw(pcm.numpy().astype("<i2").tobytes()[: len(data)])
                finished = time.monotonic()
                times.append(1000 * (finished - begin))
                if args.paced and finished > start + (tick + 1) * FRAME / RATE:
                    deadline_misses += 1
            if not times:
                raise ValueError("Empty input WAV")
        result = {
            "input": str(args.input),
            "checkpoint": str(args.checkpoint) if args.checkpoint else None,
            "untrained": args.checkpoint is None,
            "config": asdict(model.c),
            "frames": stream.tick,
            "period_ms": 80,
            "paced": args.paced,
            "max_processing_ms": max(times),
            "p95_processing_ms": float(np.percentile(times, 95)),
            "paced_deadline_misses": deadline_misses if args.paced else None,
            "voiced_ticks": voiced_ticks,
            "tools_enabled": not getattr(args, "no_tools", False),
            "processing_over_period": sum(t > 80 for t in times),
            "context_publications": stream.generations_published,
            "codec": codec.metadata,
        }
        (args.out / "report.json").write_text(json.dumps(result, indent=2) + "\n")
        print(f"{stream.tick} frames written to {args.out}", flush=True)
        return result
    finally:
        stream.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--checkpoint", type=Path)
    group.add_argument("--untrained-smoke", action="store_true")
    p.add_argument("--device", default="cpu")
    p.add_argument(
        "--pack",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "datasets/catalog.json",
    )
    p.add_argument("--role", default="Answer from authorized documents.")
    p.add_argument("--concepts", default="")
    p.add_argument("--paced", action="store_true")
    p.add_argument(
        "--no-tools",
        action="store_true",
        help="Disable tool dispatch for no-tool speech evaluation",
    )
    p.add_argument("--revision-tick", type=int, default=[], action="append")
    p.add_argument("--out", type=Path, default=new_run_path(__file__))
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    replay(args)
