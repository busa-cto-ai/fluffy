"""Render or replay a fixed panel of unfamiliar request wordings."""

import argparse
import hashlib
import json
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data"
SPLIT = json.loads((DATA / "listening.json").read_text())


def prompts():
    for voice in SPLIT["voices"]:
        for i, template in enumerate(SPLIT["requests"]):
            for word in SPLIT["names"]:
                yield (
                    voice,
                    template.format(word),
                    word,
                    DATA / voice / f"{i}-{word}.wav",
                )


def render():
    from openai import OpenAI

    from experiments.phase_b.owned_duplex.code.make_voices import render

    client = OpenAI(timeout=60)
    for voice, text, _, path in prompts():
        render(client, path, voice, text)


def evaluate(ckpt, out):
    import torch

    from experiments.phase_b.owned_duplex.code.probe import speech_frames
    from experiments.phase_b.request_context.code.panel import Case, Comparison

    from .train import BASE

    torch.set_num_threads(1)
    comp = Comparison({"recorded": BASE, "synthesized": ckpt})
    rows = []
    for voice, text, name, path in prompts():
        pcm = speech_frames(path).flatten()
        case = Case(text, "request", "A148" if name == "alpha" else "A184", pcm)
        rows.append(
            {
                "voice": voice,
                "text": text,
                "target": case.target,
                "wav": str(path.relative_to(DATA)),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "arms": comp.trial(case),
            }
        )
    report = {
        "checkpoints": comp.digests,
        "rows": rows,
        "passed": {a: sum(r["arms"][a]["passed"] for r in rows) for a in comp.arms},
    }
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report["passed"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(required=True, dest="command")
    sub.add_parser("render")
    evaluate_parser = sub.add_parser("evaluate")
    evaluate_parser.add_argument("checkpoint", type=Path)
    evaluate_parser.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.command == "render":
        render()
    else:
        args.out.mkdir(exist_ok=False, parents=True)
        evaluate(args.checkpoint, args.out)
