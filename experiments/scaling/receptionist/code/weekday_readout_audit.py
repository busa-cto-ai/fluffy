"""Swap learned weekday pooling and classification weights independently on the same frames."""

import argparse
import math
from collections import Counter
from pathlib import Path
from statistics import median

import numpy as np
import torch

from src.admission import file_hash
from src.codec import FRAME, RATE

from .callers import AcousticPolicy
from .corpus import DAYS, ROOT, WORK, write_json
from .listener_review import read
from .weekday_fit import DayReadout, data, parent_listener, predict
from .weekday_speakers import DESIGN
from .weekday_states import load


@torch.no_grad()
def audit(run, device):
    original = parent_listener()
    cohorts = {
        p: data(run / (p + ".pt"), device) for p in ("diagnostic", "fresh", "retention")
    }
    output = {}
    recorded = read(ROOT / "results/weekday-speakers-endpoints.json")["arms"]
    for arm in ("familiar-final", "varied-final"):
        path = run / arm / "listener.pt"
        model = AcousticPolicy().eval()
        model.load_state_dict(load(path))
        table = {}
        for use_pool, use_head in (
            (False, False),
            (True, False),
            (False, True),
            (True, True),
        ):
            name = {
                (0, 0): "parent",
                (1, 0): "pool_only",
                (0, 1): "classifier_only",
                (1, 1): "both",
            }[use_pool, use_head]
            head = DayReadout(original)
            if use_pool:
                head.pool.weight.copy_(model.pool.weight[1:2])
            if use_head:
                head.head.load_state_dict(model.heads[1].state_dict())
            head.to(device)
            row = {}
            for part, bank in cohorts.items():
                measure, ids = predict(head, bank)
                if name in ("parent", "both"):
                    ref = "parent" if name == "parent" else arm
                    if measure != recorded[ref]["scores"][part]:
                        raise ValueError("Weight substitution changed an endpoint")
                row[part] = {
                    "correct": measure["correct"],
                    "by_voice": measure["by_voice"],
                }
                if name == "both" and part == "diagnostic":
                    before = read(run / "parent-diagnostic-predictions.json")
                    changes = Counter()
                    for q, b, k in zip(bank[3], before, ids, strict=True):
                        if b["id"] != q["id"]:
                            raise ValueError("Changed diagnostic order")
                        old = b["weekday"] == DAYS[q["day"]]
                        new = k == q["day"]
                        changes["recovered"] += new and not old
                        changes["lost"] += old and not new
                    row[part].update(changes)
            table[name] = row
        output[arm] = {"weight": file_hash(path), "conditions": table}
    write_json(
        ROOT / "results/weekday-speakers-readout.json",
        {"design": file_hash(DESIGN), "arms": output},
    )


@torch.inference_mode()
def window_controls(run):
    from .proposal_data import CALLERS
    from .voice import read_pcm
    from .weekday_replay import ARMS, weights
    from .weekday_states import turns

    probe = read(ROOT / "results/weekday-word-probe.json")
    detail = run / "word-restrictions.json"
    if file_hash(detail) != probe["details"]:
        raise ValueError("Different timed-window intervention")
    earlier = {r["id"]: r for r in read(detail) if r["aligned"]}
    bank = load(run / "diagnostic.pt")
    cases = []
    for q, x in zip(bank["rows"], bank["states"], strict=True):
        if q["id"] not in earlier:
            continue
        r = earlier[q["id"]]
        pcm = read_pcm(WORK / "callers" / CALLERS / q["wav"])
        start, _ = turns(np.pad(pcm, (0, -len(pcm) % FRAME)).reshape(-1, FRAME))[-1]
        a, b = r["asr_word_seconds"]
        lo = math.floor(a * RATE / FRAME) - start
        hi = min(len(x), math.ceil(b * RATE / FRAME) - start + 2)
        cases.append((q, x, lo, hi))
    out = {}
    for arm in ARMS:
        model = AcousticPolicy()
        model.load_state_dict(load(weights(run, arm)))
        head = DayReadout(model)
        totals = {}
        for q, x, lo, hi in cases:
            width = hi - lo
            peers = [
                (a, b)
                for other, _, a, b in cases
                if other["speaker"] == q["speaker"] and other["id"] != q["id"]
            ]
            windows = {
                "word": (lo, hi),
                "preceding": (lo - width, lo),
                "following": (hi, hi + width),
                "fixed_same_speaker": tuple(
                    round(median(z)) for z in zip(*peers, strict=True)
                ),
            }
            for kind, (a, b) in windows.items():
                if not 0 <= a < b <= len(x):
                    continue
                segment = x[a:b]
                prediction = int(
                    head.head(
                        head.pool(segment).flatten().softmax(0) @ segment
                    ).argmax()
                )
                if (
                    kind == "word"
                    and DAYS[prediction]
                    != earlier[q["id"]]["arms"][arm]["windows"]["0"]["weighted"]
                ):
                    raise ValueError("Word intervention failed to reproduce")
                for cohort in ("all", q["speaker"]):
                    stats = totals.setdefault(cohort, {}).setdefault(
                        kind, {"correct": 0, "total": 0}
                    )
                    stats["correct"] += prediction == q["day"]
                    stats["total"] += 1
        out[arm] = totals
    write_json(
        ROOT / "results/weekday-window-controls.json",
        {"probe": file_hash(detail), "arms": out},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--window-controls", action="store_true")
    args = parser.parse_args()
    if args.window_controls:
        window_controls(args.run)
    else:
        audit(args.run, args.device)
