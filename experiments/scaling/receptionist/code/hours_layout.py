"""Diagnose the frozen reader and voice with known branch and hours requests for every weekday."""

import argparse
from pathlib import Path

import numpy as np
import torch

from experiments.phase_b.b1_speech.code.build import write_wav
from experiments.phase_b.b1_speech.code.score_crossed import load_transcriber
from src.context import Pack

from .corpus import DAYS, ROOT, WORK, write_json
from .hours_data import BOTH
from .hours_review import handbooks, score, score_signal
from .reasoning_data import BASE
from .session import Receptionist


def per_day(pack, gold):
    docs = []
    for row in pack.docs.values():
        if row["id"] != gold["source"]:
            docs.append(row)
            continue
        body = row["sections"]["entry"]
        intro, facts = body.split("Standard weekday arrangements: ")
        body = intro + " ".join(f"Specifically on {day}: {facts}" for day in DAYS)
        docs.append(dict(row, sections={"entry": body}))
    return Pack({"scope": pack.scope, "documents": docs})


def weekday_spans(book, gold, day):
    body = book.docs[gold["source"]]["sections"]["entry"]
    start = body.index(f"Specifically on {day}:")
    spans = {}
    for field, span in gold["spans"].items():
        if span:
            value = span["value"]
            offset = body.index(value, start)
            spans[field] = {"span": [offset, offset + len(value)], "value": value}
        else:
            spans[field] = None
    return dict(gold, spans=spans)


@torch.inference_mode()
def diagnose(run, device):
    engine = Receptionist(
        BASE / "listener.pt",
        BASE / "retrieval.pt",
        BASE / "reader.pt",
        BASE / "voice.pt",
        device,
        reader_query="top1",
        assets=BASE,
    )
    asr = load_transcriber(WORK.parent / "whisper-small.en", device)
    site = torch.tensor([[1.0, 0.0, 0.0]], device=device)
    field = torch.eye(BOTH + 1, device=device)[BOTH : BOTH + 1]
    folder = run / "reader-layout"
    folder.mkdir(exist_ok=True)
    scored = folder / "asr-input"
    scored.mkdir(exist_ok=True)
    records = []
    cache = {}
    for condition, base, gold in handbooks():
        for layout, book in (("default", base), ("explicit", per_day(base, gold))):
            for i, day in enumerate(DAYS):
                ref = gold
                if layout == "explicit" and gold["source"]:
                    ref = weekday_spans(book, gold, day)
                codes, utterance, trace = engine.plan(
                    book,
                    (site, torch.eye(len(DAYS), device=device)[i : i + 1], field),
                    0,
                )
                pcm = np.concatenate([t.numpy() for t in engine.speaker.decode(codes)])
                heard = score_signal(pcm, asr, cache, scored)
                path = folder / f"{condition}-{layout}-{day}.wav"
                write_wav(path, pcm)
                result = score(
                    heard, [dict(trace, kind="grounded", label=utterance)], ref
                )
                records.append(
                    {
                        "condition": condition,
                        "layout": layout,
                        "day": day,
                        "gold": ref,
                        "trace": trace,
                        "heard": heard,
                        "scores": result,
                        "wav": path.name,
                    }
                )
    report = {}
    for layout in ("default", "explicit"):
        report[layout] = {}
        for cond in ("original", "revised", "partial", "empty"):
            scores = [
                r["scores"]
                for r in records
                if (r["layout"], r["condition"]) == (layout, cond)
            ]
            report[layout][cond] = {
                k: sum(s[k] for s in scores)
                for k in (
                    "source_version",
                    "two_spans",
                    "planned",
                    "audible",
                    "exact_sentence",
                    "abstained",
                )
            }
    write_json(
        ROOT / "results/human-hours-layout.json",
        {
            "stage": "post-hoc reader and acoustic rendering, with known site, field and weekday",
            "weights": engine.checkpoints,
            "weekdays": list(DAYS),
            "scores": report,
            "rows": records,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    diagnose(args.run, args.device)
