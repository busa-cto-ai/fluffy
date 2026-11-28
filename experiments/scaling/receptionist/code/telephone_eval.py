"""Measure complete-request recall and false activations on held-out voices and matched controls."""

import argparse
import fcntl
import json
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

import torch

from src.admission import file_hash
from src.codec import MimiCodec

from .callers import AcousticPolicy
from .corpus import ROOT, WORK, write_json
from .hours_data import BOTH, HUMAN
from .hours_fit import capture, telephone
from .hours_review import panels
from .listener_review import read
from .reasoning_data import BASE
from .refine_voice import atomic_save
from .telephone_data import INDEX
from .telephone_fit import ARMS, OLD
from .voice import CODEC, read_pcm
from .weekday_fit import parent_listener
from .weekday_states import load

FRESH = INDEX / "harper-introduced.json"
SOCIAL = INDEX / "harper-social.json"
DURATIONS = (
    "2277-149897-0005",
    "6313-66125-0017",
    "6319-64726-0015",
    "652-129742-0018",
    "7850-73752-0001",
    "7850-73752-0008",
    "84-121550-0000",
)


def path_for(run, arm):
    return (OLD if arm == "original" else run / arm) / "listener.pt"


def items():
    for group, pairs in panels():
        for r, p in pairs:
            yield group, r, p, False, r.get("field", BOTH), True
    old_speakers = {r["speaker"] for r in read(HUMAN)["rows"]}
    for group, path, dirname, label in (
        ("introduced", FRESH, "clips", BOTH),
        ("social", SOCIAL, "social", -1),
    ):
        for r in read(path)["rows"]:
            p = WORK / "human-fields" / dirname / (r["id"] + ".wav")
            if (
                r["language"] != "en"
                or file_hash(p) != r["wav_sha256"]
                or ((r["speaker"] in old_speakers) != (group == "social"))
            ):
                raise ValueError("Mismatched telephone control")
            yield group, r, p, False, label, r.get("primary", True)
    s = INDEX.parent / "librispeech/dev.jsonl"
    fit_people = {r["speaker"] for r in read(INDEX / "librispeech-hours.json")["rows"]}
    for line in s.open():
        r = json.loads(line)
        if r["session_id"] in DURATIONS:
            if "HOURS" not in r["transcript"].split() or r["group"] in fit_people:
                raise ValueError("Incorrect duration control")
            yield (
                "narration",
                {"id": r["session_id"], "speaker": r["group"]},
                s.parent / r["wav"],
                True,
                -1,
                True,
            )


def states(run, device):
    model = SimpleNamespace(
        device=device,
        listener=parent_listener().to(device),
        input=MimiCodec(device, weights=CODEC),
    )
    bank = []
    for group, r, p, filtered, field, primary in items():
        signal = read_pcm(p)
        turns = capture(model, telephone(signal) if filtered else signal, 2)
        bank.append(
            {
                "id": r["id"],
                "speaker": r["speaker"],
                "field": field,
                "primary": primary,
                "group": group,
                "input": file_hash(p),
                "states": turns,
            }
        )
    atomic_save(
        {
            "records": bank,
            "source": file_hash(Path(__file__)),
            "listener": file_hash(BASE / "listener.pt"),
        },
        run / "caller-controls.pt",
    )


@torch.inference_mode()
def score(run, arm):
    path = path_for(run, arm)
    model = AcousticPolicy.from_weights(load(path)).eval()
    existing = load(run / "caller-controls.pt")
    if existing["source"] != file_hash(Path(__file__)) or existing[
        "listener"
    ] != file_hash(BASE / "listener.pt"):
        raise ValueError("Different caller feature provenance")
    bank = existing["records"]
    more = load(run / "development-states.pt")
    for r, h in zip(more["rows"], more["states"], strict=True):
        bank.append(
            {
                "id": r["id"],
                "group": "taskmaster-"
                + r["channel"]
                + ("-contrast" if r["prompt"].startswith("contrast") else ""),
                "field": r["field"],
                "states": [h],
                "primary": True,
            }
        )
    for r in more["excluded"]:
        bank.append(
            {
                "id": r["id"],
                "group": "taskmaster-"
                + r["channel"]
                + ("-contrast" if r["id"].startswith("contrast") else ""),
                "field": r["field"],
                "states": [],
                "primary": True,
            }
        )
    counts = defaultdict(Counter)
    records = []
    for r in bank:
        field = r["field"]
        outputs = []
        for h in r["states"]:
            n = torch.tensor([len(h)])
            _, _, one = model.readout(h[None], n)
            value = model.hours(h[None], n).item()
            outputs.append(
                {
                    "single": int(one.argmax()),
                    "margin": value,
                    "field": BOTH if value > 0 else int(one.argmax()),
                }
            )
        groups = [r["group"]]
        if r["group"] == "introduced" and r["primary"]:
            groups.append("introduced-primary")
        for group in groups:
            c = counts[group]
            c["recordings"] += 1
            c["one_endpoint"] += len(outputs) == 1
            yes = field == BOTH
            c["both" if yes else "other"] += 1
            c["any_false_both"] += not yes and any(t["field"] == BOTH for t in outputs)
            c["true_both"] += yes and len(outputs) == 1 and outputs[0]["field"] == BOTH
            if field >= 0:
                c["correct_field"] += len(outputs) == 1 and outputs[0]["field"] == field
        records.append(
            {k: v for k, v in r.items() if k != "states"} | {"outputs": outputs}
        )
    write_json(run / f"decisions-{arm}.json", records)
    write_json(
        ROOT / f"results/telephone-listener-{arm}.json",
        {
            "listener": file_hash(path),
            "counts": dict(counts),
            "control_bank": file_hash(run / "caller-controls.pt"),
            "synthetic_bank": file_hash(run / "development-states.pt"),
            "decisions": file_hash(run / f"decisions-{arm}.json"),
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("action", choices=("states", "original", *ARMS))
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    with (a.run / (a.action + "-eval.lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if a.action == "states":
            states(a.run, a.device)
        else:
            score(a.run, a.action)
