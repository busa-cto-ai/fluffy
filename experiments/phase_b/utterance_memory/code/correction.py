"""Compare utterance memory on a barge-in with a fresh session hearing the same speech."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import torch

from experiments.phase_a.tool_replay.code.run import PACK
from experiments.phase_b.owned_duplex.code.model import FRAME
from experiments.phase_b.owned_duplex.code.session import Session, load
from experiments.phase_b.owned_duplex.code.train import utterance
from experiments.phase_b.request_context.code.panel import clip
from experiments.runs import new_run_path


def probe(checkpoint, out):
    torch.set_num_threads(1)
    model, bank, paths = load(checkpoint)
    pack = json.loads(PACK.read_text())
    silence = torch.zeros(FRAME, dtype=torch.int16)
    cases = []
    for kind in ("request", "mention"):
        pcm = torch.from_numpy(clip("fable", f"bravo_{kind}").copy())
        correction = torch.nn.functional.pad(pcm, (0, -len(pcm) % FRAME)).view(
            -1, FRAME
        )
        live, fresh = [Session(model, bank, pack, delay=lambda *_: 0) for _ in range(2)]
        try:
            for frame in utterance("alpha", "alloy"):
                live.step(frame)
            for _ in range(100):
                _, unit = live.step(silence)
                if unit:
                    break
                time.sleep(0.001)
            if not live.previous:
                raise RuntimeError("Assistant did not begin the first answer")
            start = live.tick
            divergence = []
            units = []
            for frame in [*correction, *([silence] * 120)]:
                _, unit = live.step(frame)
                fresh.step(frame)
                units.append(unit)
                if fresh.intent_summary is not None and not torch.equal(
                    live.intent_summary, fresh.intent_summary
                ):
                    divergence.append(live.tick)
                if live.jobs or fresh.jobs:
                    time.sleep(0.001)
            events = [e for e in live.events if e["tick"] > start]
            onset = next(e for e in events if e["kind"] == "input_onset")
            # Include only frames starting with the first voiced input tick.
            after = units[onset["tick"] - start - 1 :]
            sources = [
                e["record"]["source_id"] for e in events if e["kind"] == "evidence"
            ]
            dispatches = [e for e in events if e["kind"] == "dispatch"]
            expected = paths[1] if kind == "request" else []
            first = next((i for i, unit in enumerate(after) if unit), len(after))
            checks = {
                "barge_in_at_onset": any(
                    e["kind"] == "barge_in" and e["tick"] == onset["tick"]
                    for e in events
                ),
                "first_frame_silent_unit": after[0] == 0,
                "summary_matches_fresh_every_tick": not divergence,
                "dispatches": len(dispatches) == int(kind == "request"),
                "source": sources == (["shipment_A184"] if kind == "request" else []),
                "spoken_units": after[first : first + len(expected)] == expected
                and not any(after[first + len(expected) :]),
            }
            cases.append(
                {
                    "interruption": kind,
                    "checks": checks,
                    "events": events,
                    "divergent_ticks": divergence,
                }
            )
        finally:
            live.close()
            fresh.close()
    report = {
        "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "cases": cases,
    }
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print([c["checks"] for c in cases])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--out", type=Path, default=new_run_path(__file__))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    probe(args.checkpoint, args.out)
