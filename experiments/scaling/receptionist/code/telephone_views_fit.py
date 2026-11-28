"""Fit the same complete-hours readout on repeated or channel-varied versions of each question."""

import argparse
import fcntl
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from src.admission import file_hash
from src.checkpoint import restore_checkpoint, save_checkpoint

from .callers import AcousticPolicy, HoursReadout
from .corpus import ROOT, write_json
from .field_fit import batch
from .hours_data import BOTH
from .listener_review import read
from .recorded_fields import PARENT_RUN
from .refine_voice import atomic_save
from .telephone_data import SPLITS
from .telephone_fit import OLD, REHEARSAL, pool, sample
from .weekday_states import load

ARMS = ("repeat-channel", "varied-channel")
STEPS = 8000
SEED = 9503


def matched_bank(original, variants, arm):
    if arm not in ARMS:
        raise ValueError("Unknown training condition")
    clean = {}
    for r, h in zip(original["rows"], original["states"], strict=True):
        if r["split"] != SPLITS["fit"]:
            raise ValueError("Unexpected original split")
        if r["channel"] == "telephone":
            clean[r["id"]] = (r, h)
    bank = {"rows": [], "states": []}
    keys = set()
    for v, h in zip(variants["rows"], variants["states"], strict=True):
        key = (v["id"], v["view"])
        if key in keys or v["view"] not in (0, 1) or v["split"] != SPLITS["fit"]:
            raise ValueError("Wrong view identity or split")
        keys.add(key)
        if v["id"] not in clean:
            continue
        r, baseline = clean[v["id"]]
        if r["field"] != v["field"] or r["sha256"] != v["wav_sha256"]:
            raise ValueError("Different caller source or target")
        bank["rows"].extend((v, v))
        bank["states"].extend((baseline, h if arm == "varied-channel" else baseline))
    return bank


def fit(run, arm, device):
    report = read(ROOT / "results/telephone-listener-training.json")["lexical"]
    paths = {
        "parent": PARENT_RUN / "lexical/listener.pt",
        "parent_heads": PARENT_RUN / "lexical/last.pt",
        "wording": PARENT_RUN / "fit-states.pt",
        "old": OLD / "training-states.pt",
        "rehearsal": REHEARSAL,
        "lexical": PARENT_RUN / "lexical-states.pt",
        "views": run / "views.pt",
    }
    digests = {k: file_hash(p) for k, p in paths.items()}
    expected = {
        "parent": report["listener"],
        "parent_heads": report["checkpoint"],
        "views": read(ROOT / "results/telephone-views-data.json")["bank"],
    }
    expected.update(
        {k: report["provenance"][k] for k in ("wording", "old", "rehearsal", "lexical")}
    )
    if expected != digests:
        raise ValueError("Starting weights or training artifacts changed")
    repeated = matched_bank(load(paths["wording"]), load(paths["views"]), arm)
    old, word = load(paths["old"]), load(paths["lexical"])
    pools = (
        [pool(old, y, device) for y in (True, False)]
        + [pool(repeated, y, device) for y in (True, False)]
        + [batch(load(REHEARSAL), device)]
    )
    lex = [pool(word, y, device, lexical=True) for y in (True, False)]
    torch.manual_seed(SEED)
    parent = load(paths["parent"])
    model = AcousticPolicy.from_weights(parent)
    gate = model.hours
    aux = HoursReadout(gate.pool.in_features)
    aux.pool, aux.classifier[0] = gate.pool, gate.classifier[0]
    heads = nn.ModuleDict({"intent": gate, "word": aux}).to(device)
    heads.load_state_dict(load(paths["parent_heads"])["policy"])
    opt = torch.optim.AdamW(heads.parameters(), lr=0.00018, weight_decay=0.001)
    folder = run / arm
    folder.mkdir(exist_ok=True)
    ck = folder / "last.pt"
    prov = {
        **digests,
        "arm": arm,
        "steps": STEPS,
        "seed": SEED,
        "trainer": file_hash(Path(__file__)),
        "matched_view_pairs": len(repeated["rows"]) // 2,
        "source_recordings": len({r["id"] for r in repeated["rows"]}),
    }
    start = restore_checkpoint(ck, heads, opt, prov) if ck.exists() else 0
    for step in range(start + 1, STEPS + 1):
        rng = torch.Generator().manual_seed(SEED + step)
        opt.zero_grad(set_to_none=True)
        for group, size in zip(pools, (10, 10, 17, 17, 10), strict=True):
            x, n, y = sample(group, size, rng)
            (
                F.binary_cross_entropy_with_logits(
                    gate(x, n).flatten(), (y == BOTH).float()
                )
                * (size / 64)
            ).backward()
        for group in lex:
            x, n, y = sample(group, 20, rng)
            (
                F.binary_cross_entropy_with_logits(aux(x, n).flatten(), y.float()) * 0.2
            ).backward()
        torch.nn.utils.clip_grad_norm_(heads.parameters(), 1, error_if_nonfinite=True)
        opt.param_groups[0]["lr"] = 0.000018 + 0.000162 * (1 - step / STEPS)
        opt.step()
        if step % 500 == 0:
            save_checkpoint(ck, heads, opt, step, prov)
    weights = model.cpu().state_dict()
    if any(
        not v.equal(weights[k]) for k, v in parent.items() if not k.startswith("hours.")
    ):
        raise ValueError("The parent speech encoder or single-field readout changed")
    path = folder / "listener.pt"
    if path.exists():
        saved = load(path)
        if saved.keys() != weights.keys() or any(
            not v.equal(saved[k]) for k, v in weights.items()
        ):
            raise ValueError("Existing listener differs")
    else:
        atomic_save(weights, path)
    write_json(
        ROOT / f"results/telephone-views-fit-{arm}.json",
        {"listener": file_hash(path), "checkpoint": file_hash(ck), "provenance": prov},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("arm", choices=ARMS)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    with (a.run / (a.arm + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        fit(a.run, a.arm, a.device)
