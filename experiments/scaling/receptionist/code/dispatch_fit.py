"""Fit a binary lookup head on frozen causal speech states with matched training budgets."""

import argparse
import fcntl
import hashlib
from pathlib import Path
from types import SimpleNamespace

import torch
from torch.nn import functional as F

from src.admission import file_hash
from src.checkpoint import restore_checkpoint, save_checkpoint
from src.codec import MimiCodec

from .admission import verify_rows
from .callers import AcousticPolicy, HoursReadout
from .corpus import ROOT, WORK, write_json
from .dispatch_data import BASE as HARPER_AUDIO
from .dispatch_data import SPLIT, SPOKEN
from .field_fit import batch
from .hours_fit import capture, telephone
from .listener_review import read
from .recorded_fields import PARENT_RUN
from .refine_voice import atomic_save
from .telephone_data import INDEX
from .telephone_eval import path_for
from .telephone_fit import OLD
from .voice import CODEC, read_pcm
from .weekday_states import load

ARMS = ("scripted", "telephone")


def prepare(run, device):
    parent = path_for(PARENT_RUN, "lexical")
    prov = {
        k: file_hash(p)
        for k, p in {
            "synthetic": INDEX / (SPLIT + ".jsonl"),
            "native": SPOKEN,
            "codec": CODEC,
            "listener": parent,
            "builder": Path(__file__),
        }.items()
    }
    dest = run / "action-negatives.pt"
    if dest.exists():
        if load(dest)["provenance"] != prov:
            raise ValueError("Negative features changed")
        return
    engine = SimpleNamespace(
        device=device,
        listener=AcousticPolicy.from_weights(load(parent)).eval().to(device),
        input=MimiCodec(device, weights=CODEC),
    )
    root = WORK / "callers" / SPLIT
    synth = read(root / "manifest.json")
    verify_rows(SPLIT, "input", synth)
    inventory = [(r, root / r["wav"], "scripted") for r in synth]
    inventory += [
        (r, HARPER_AUDIO / "dispatch" / (r["id"] + ".wav"), "telephone")
        for r in read(SPOKEN)["rows"]
    ]
    rows = []
    states = []
    excluded = []
    for r, p, kind in inventory:
        if r["language"] != "en" or file_hash(p) != (
            r.get("sha256") or r["wav_sha256"]
        ):
            raise ValueError("Changed negative caller recording")
        pcm = read_pcm(p)
        signals = [("original", pcm)]
        if kind == "scripted":
            signals.append(("filtered", telephone(pcm)))
        for channel, signal in signals:
            turns = capture(engine, signal, 2)
            if len(turns) != 1:
                excluded.append(
                    {"id": r["id"], "channel": channel, "turns": len(turns)}
                )
                continue
            rows.append({**r, "kind": kind, "channel": channel})
            states.append(turns[0])
    atomic_save(
        {"provenance": prov, "rows": rows, "states": states, "excluded": excluded}, dest
    )


def held(r):
    # Channels and alternate voices of a question stay together. Real non-request
    # calibration uses entire speakers, including narration.
    if r.get("kind") == "telephone" or r["split"] == "train-lexical":
        key = str(r["speaker"])
    else:
        key = r["text"].strip().casefold()
    return (
        int.from_bytes(
            hashlib.sha256(("dispatch-cal/" + key).encode()).digest()[:4], "big"
        )
        % 5
        == 0
    )


def subset(ds, group, device):
    groups = []
    for cal in (False, True):
        ix = [i for i, r in enumerate(ds["rows"]) if group(r) and held(r) == cal]
        if not ix:
            raise ValueError("Empty action training or calibration stratum")
        groups.append(batch(ds, device, ix)[:2])
    return groups


def training(run, device):
    neg = load(run / "action-negatives.pt")
    prior = read(ROOT / "results/telephone-listener-training.json")["lexical"]
    paths = {
        "new": PARENT_RUN / "fit-states.pt",
        "old": OLD / "training-states.pt",
        "narration": PARENT_RUN / "lexical-states.pt",
        "controls": run / "action-negatives.pt",
    }
    pools = []
    for name in ("new", "old", "narration"):
        data = load(paths[name])
        if (
            file_hash(paths[name])
            != prior["provenance"][
                {"new": "wording", "old": "old", "narration": "lexical"}[name]
            ]
        ):
            raise ValueError("Unmatched earlier training states")
        pools.append(subset(data, lambda r: True, device))
    pools.extend(subset(neg, lambda r, k=k: r["kind"] == k, device) for k in ARMS)
    provenance = {k: file_hash(p) for k, p in paths.items()}
    provenance.update(
        trainer=file_hash(Path(__file__)),
        listener=prior["listener"],
        seed=2917,
        steps=6000,
    )
    report = {}
    for arm in ARMS:
        torch.manual_seed(2917)
        model = HoursReadout(pools[0][0][0].size(-1)).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=0.00045, weight_decay=0.001)
        folder = run / "action" / arm
        folder.mkdir(exist_ok=True, parents=True)
        ck = folder / "last.pt"
        prov = provenance | {"arm": arm}
        start = restore_checkpoint(ck, model, opt, prov) if ck.exists() else 0
        for step in range(start + 1, 6001):
            rng = torch.Generator().manual_seed(2917 + step)
            opt.zero_grad(set_to_none=True)
            for idx, size in (
                (0, 20),
                (1, 12),
                (2, 8),
                (3, 16),
                (3 if arm == "scripted" else 4, 8),
            ):
                x, lens = pools[idx][0]
                sample = torch.randint(len(lens), (size,), generator=rng).to(device)
                logits = model(x[sample], lens[sample]).flatten()
                y = torch.full_like(logits, float(idx < 2))
                (F.binary_cross_entropy_with_logits(logits, y) * size / 64).backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1, error_if_nonfinite=True
            )
            opt.param_groups[0]["lr"] = 0.000045 + 0.000405 * (1 - step / 6000)
            opt.step()
            if step % 500 == 0:
                save_checkpoint(ck, model, opt, step, prov)
        with torch.inference_mode():
            cal = [
                torch.cat(
                    [
                        model(b, k).flatten().cpu()
                        for b, k in zip(x.split(32), n.split(32), strict=True)
                    ]
                )
                for _, (x, n) in pools
            ]
            # Fix the operating point using only known in-domain calibration requests.
            cutoff = min(0.0, float(torch.quantile(torch.cat(cal[:2]), 0.05)))
        out = folder / "gate.pt"
        bundle = {
            "model": model.cpu().state_dict(),
            "threshold": cutoff,
            "listener": prior["listener"],
        }
        if out.exists():
            saved = load(out)
            if (
                saved["threshold"] != cutoff
                or saved["listener"] != bundle["listener"]
                or any(
                    not t.equal(saved["model"][k]) for k, t in bundle["model"].items()
                )
            ):
                raise ValueError("Refusing to replace a different action export")
        else:
            atomic_save(bundle, out)
        report[arm] = {
            "provenance": prov,
            "weights": file_hash(out),
            "checkpoint": file_hash(ck),
            "threshold": cutoff,
            "parameters": sum(p.numel() for p in model.parameters()),
            "calibration": {
                name: {
                    "dispatched": int((v >= cutoff).sum()),
                    "available": len(v),
                    "training": len(pools[i][0][1]),
                }
                for i, (name, v) in enumerate(
                    zip(
                        (
                            "natural-wording",
                            "earlier-requests",
                            "narration",
                            "synthetic-controls",
                            "telephone-controls",
                        ),
                        cal,
                        strict=True,
                    )
                )
            },
        }
    write_json(ROOT / "results/recorded-fields-action-training.json", report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("part", choices=("prepare", "fit"))
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    with (a.run / "action-training.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        (prepare if a.part == "prepare" else training)(a.run, a.device)
