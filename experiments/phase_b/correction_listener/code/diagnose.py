"""Trace both gates on the previous failed correction at real session decision ticks."""

import argparse
import json
from pathlib import Path

import torch

from experiments.phase_a.tool_replay.code.run import PACK
from experiments.phase_b.owned_duplex.code.model import FRAME
from experiments.phase_b.owned_duplex.code.probe import speech_frames
from experiments.phase_b.owned_duplex.code.session import Session, load

from .data import BASE, ROOT, SPEC


@torch.inference_mode()
def trace(path):
    model, bank, _ = load(BASE)
    session = Session(model, bank, json.loads(PACK.read_text()), tools=False)
    rows = []
    silence = torch.zeros(FRAME, dtype=torch.int16)
    try:
        for frame in [*speech_frames(path), *([silence] * 12)]:
            session.step(torch.as_tensor(frame))
            s = session.intent_summary
            if session.quiet in (2, 5) and s is not None:
                rows.append(
                    {
                        "tick": session.tick,
                        "quiet": session.quiet,
                        "start": session.intent_start,
                        "request": model.intent.request(s).softmax(-1)[0].tolist(),
                        "name": model.intent.identity(s).softmax(-1)[0].tolist(),
                        "query": model.query.argument_logits(
                            model.intent.snapshot(s), 1
                        )
                        .softmax(-1)[0]
                        .tolist(),
                    }
                )
        return {
            "source": str(path.relative_to(ROOT.parent)),
            "windows": rows,
            "events": session.events,
        }
    finally:
        session.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    rows = [
        trace(ROOT.parent / "neural_speech/data" / file)
        for file in SPEC["primary_previous"]
    ]
    (args.out / "report.json").write_text(json.dumps(rows, indent=2) + "\n")
    print(rows[1])
