"""Score the two deployed code paths on identical waveforms, including prefix removal."""

import argparse
import hashlib
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from experiments.phase_b.owned_duplex.code.model import FRAME, WINDOW
from experiments.phase_b.owned_duplex.code.train import utterance
from experiments.phase_b.request_context.code.panel import (
    CANDIDATE,
    SPEC,
    Case,
    Comparison,
    stimuli,
    summary,
)
from experiments.runs import new_run_path

from .voices import SPLIT, frames, prompts


def held_out():
    # New complete Flite utterances in a voice excluded from this head's training.
    for word, code in (("alpha", "A148"), ("bravo", "A184")):
        for kind, text, target in (
            ("request", f"Can you check the departure time of {word} for me", code),
            ("mention", f"We were practicing the word {word} this morning", None),
            ("request", f"I wonder when the shipment called {word} is due", code),
            ("mention", f"Yesterday I heard {word} on the radio", None),
        ):
            yield Case(text, kind, target, utterance(text, "awb").flatten().numpy())


def evaluate(path, out, confirm):
    torch.set_num_threads(1)
    comp = Comparison({"calibrated": CANDIDATE, "memory": path})
    rows, pairs = [], []
    for voice, other in (SPEC["voices"], SPEC["voices"][::-1]):
        cases = list(stimuli(voice, other))
        for case in cases:
            rows.append(score(comp, case, voice))
        for word in ("alpha", "bravo"):
            request, mention = [
                c for c in cases if c.name.startswith(f"{word}-paired-")
            ]
            last_difference = int(np.flatnonzero(request.pcm != mention.pcm)[-1])
            suffix = request.pcm[last_difference + 1 :]
            assert len(suffix) > WINDOW * FRAME
            masked = request.pcm.copy()
            masked[: last_difference + 1] = 0
            erased = comp.trial(replace(request, pcm=masked))
            matching = [
                r
                for r in rows
                if r["voice"] == voice and r["case"] in (request.name, mention.name)
            ]
            pairs.append(
                {
                    "voice": voice,
                    "word": word,
                    "identical_suffix_seconds": len(suffix) / 24000,
                    "both_correct": {
                        a: all(r["arms"][a]["passed"] for r in matching)
                        for a in comp.arms
                    },
                    "request_with_prefix_erased": erased,
                }
            )
    fresh = [score(comp, c, "awb") for c in held_out()]
    report = {
        "checkpoint_sha256": comp.digests,
        "rows": rows,
        "summary": summary(rows),
        "pairs": pairs,
        "held_out_flite": fresh,
        "held_out_summary": summary(fresh),
    }
    if confirm:
        voice = SPLIT["confirmation_voice"]
        confirmation = []
        for key, text, wanted, identity in prompts(confirm=True):
            target = ("A148", "A184")[identity - 1] if wanted else None
            case = Case(
                text,
                "request" if wanted else "mention",
                target,
                frames(voice, key).flatten().numpy(),
            )
            confirmation.append(score(comp, case, voice))
        report["confirmation"] = confirmation
        report["confirmation_summary"] = summary(confirmation)
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(report["summary"]),
        json.dumps(report["held_out_summary"]),
        flush=True,
    )


def score(comp, case, voice):
    return {
        "voice": voice,
        "case": case.name,
        "target": case.target,
        "category": case.category,
        "pcm_sha256": hashlib.sha256(case.pcm.tobytes()).hexdigest(),
        "arms": comp.trial(case),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--out", type=Path, default=new_run_path(__file__))
    parser.add_argument("--confirm", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    evaluate(args.checkpoint, args.out, args.confirm)
