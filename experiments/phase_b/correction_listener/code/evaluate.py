"""Use each recording for both listeners, including requests made during real output."""

import argparse
import hashlib
import json
import time
from collections import defaultdict
from pathlib import Path

import torch

from experiments.phase_b.neural_speech.code.listening import prompts as previous_panel
from experiments.phase_b.owned_duplex.code.model import FRAME, IDS
from experiments.phase_b.owned_duplex.code.probe import speech_frames
from experiments.phase_b.owned_duplex.code.session import Session
from experiments.phase_b.owned_duplex.code.train import utterance
from experiments.phase_b.request_context.code.panel import Case, Comparison, stimuli
from experiments.runs import new_run_path

from .data import BASE, ROOT, clips


def interrupt(comp, frames, target, word):
    first_name = "bravo" if word == "alpha" else "alpha"
    prompt = utterance(first_name, "alloy")
    result = {}
    for arm, (model, bank, paths) in comp.arms.items():
        s = Session(model, bank, comp.pack, delay=lambda *_: 0)
        silence = torch.zeros(FRAME, dtype=torch.int16)
        try:
            for frame in prompt:
                s.step(frame)
            audible = False
            for _ in range(120):
                pcm, _ = s.step(silence)
                if pcm.float().square().mean().sqrt() > 250:
                    audible = True
                    break
                if s.jobs:
                    time.sleep(0.001)
            start = s.tick
            units = []
            for frame in [*frames, *([silence] * 120)]:
                _, unit = s.step(frame)
                units.append(unit)
                if s.jobs:
                    time.sleep(0.001)
            events = [e for e in s.events if e["tick"] > start]
            sources = [
                e["record"]["source_id"] for e in events if e["kind"] == "evidence"
            ]
            calls = sum(e["kind"] == "dispatch" for e in events)
            cut = any(
                e["kind"] == "barge_in" and e["tick"] == start + 1 for e in events
            )
            expected = paths[IDS.index(target)] if target else []
            onset = next((i for i, u in enumerate(units) if u), len(units))
            passed = (
                audible
                and cut
                and calls == int(bool(target))
                and sources == ([f"shipment_{target}"] if target else [])
                and units[onset : onset + len(expected)] == expected
                and not any(units[onset + len(expected) :])
            )
            result[arm] = {
                "passed": passed,
                "first_reply_audible": audible,
                "cut_on_first_frame": cut,
                "sources": sources,
                "dispatches": calls,
                "spoken_frames": sum(bool(u) for u in units),
            }
        finally:
            s.close()
    return result


def evaluate(path, out, confirm):
    torch.set_num_threads(1)
    comp = Comparison({"baseline": BASE, "candidate": path})
    rows = []
    datasets = [("fresh", clips("test"))]
    if confirm:
        datasets.append(("confirmation", clips("test", dialogue=True)))
    for panel, entries in datasets:
        for group, name, voice, text, wav in entries:
            pcm = torch.from_numpy(speech_frames(wav))
            target = None if group == "mention" else IDS[("alpha", "bravo").index(name)]
            c = Case(text, group, target, pcm.numpy().flatten())
            record = {
                "voice": voice,
                "text": text,
                "group": group,
                "target": target,
                "wav": str(wav.relative_to(ROOT)),
                "sha256": hashlib.sha256(wav.read_bytes()).hexdigest(),
            }
            rows.append(dict(record, panel=panel, arms=comp.trial(c)))
            if panel == "confirmation" or group in ("correction", "mention"):
                rows.append(
                    dict(
                        record,
                        panel="interrupt"
                        if panel == "fresh"
                        else "confirmation_interrupt",
                        arms=interrupt(comp, pcm, target, name),
                    )
                )
    for voice, text, name, wav in previous_panel():
        target = IDS[("alpha", "bravo").index(name)]
        c = Case(text, "request", target, speech_frames(wav).flatten())
        rows.append(
            {
                "panel": "previous",
                "group": "request",
                "voice": voice,
                "text": text,
                "target": target,
                "arms": comp.trial(c),
            }
        )
    for voice, other in (("onyx", "fable"), ("fable", "onyx")):
        for c in stimuli(voice, other):
            rows.append(
                {
                    "panel": "reference",
                    "group": c.category,
                    "voice": voice,
                    "text": c.name,
                    "target": c.target,
                    "arms": comp.trial(c),
                }
            )
    summary = defaultdict(lambda: {"total": 0, **dict.fromkeys(comp.arms, 0)})
    for row in rows:
        score = summary[row["panel"] + "/" + row["group"]]
        score["total"] += 1
        for arm, r in row["arms"].items():
            score[arm] += int(r["passed"])
    report = {"checkpoints": comp.digests, "summary": summary, "rows": rows}
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("--out", type=Path, default=new_run_path(__file__))
    ap.add_argument("--confirm", action="store_true")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    evaluate(args.checkpoint, args.out, args.confirm)
