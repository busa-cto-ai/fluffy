"""Rehearse ordinary schedules in the no-directive branch of the first policy reader."""

import argparse
import fcntl
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from src.admission import file_hash
from src.checkpoint import restore_checkpoint, save_checkpoint

from .corpus import ROOT, write_json
from .default_rule_fit import HASHES, REHEARSAL
from .default_rules import DESIGN as DEFAULTS
from .evidence import SpanPolicy, collate
from .governing_fit import assess
from .inheritance_review import human
from .refine_voice import atomic_save
from .weekday_states import load

EARLIER = Path("runs/receptionist-default-rules-01")
STEPS = 6000


@torch.inference_mode()
def cache(reader, rows, device):
    inputs = []
    handle = reader.policy.general.register_forward_pre_hook(
        lambda mod, params: inputs.append(params[0][0])
    )
    means = []
    base = []
    targets = []
    states = []
    try:
        for row in rows:
            x, g, y, _, _ = collate([row], device)
            feat, v, parent, _, _ = reader.context(x, g)
            directive, *_ = reader.policy(feat, v)
            h = inputs.pop()
            if directive.argmax(-1) != 0:
                continue
            states.append(h)
            means.append(h.mean(0))
            base.append(parent[0].T)
            targets.append(y[0, :, 0] + 1)
    finally:
        handle.remove()
    return states, means, base, targets


def fit(run, device):
    folder = run / "general"
    folder.mkdir(exist_ok=True)
    base = run / "reader.pt"
    saved = load(base)
    reader = SpanPolicy.from_bundle(saved).eval().to(device)
    parent = load(EARLIER / "fit.pt")
    if (
        parent["provenance"]["design"] != file_hash(DEFAULTS)
        or parent["provenance"]["part"] != "fit"
        or file_hash(REHEARSAL / "fit.pt") != HASHES["fit"]
    ):
        raise ValueError("Incompatible study data")
    rows = [
        r
        for r in parent["rows"]
        if r["family"] not in ("exception", "partial-exception")
    ]
    banks = [
        cache(reader, items, device)
        for items in (rows, load(REHEARSAL / "fit.pt")["rows"])
    ]
    n, m = [len(b[0]) for b in banks]
    states, means, parent_logits, targets = [
        left + right for left, right in zip(*banks, strict=True)
    ]
    h = pad_sequence(states, batch_first=True)
    mean = torch.stack(means)
    old = pad_sequence(parent_logits, batch_first=True, padding_value=-1e4).transpose(
        1, 2
    )
    y = torch.stack(targets)
    layers = nn.ModuleDict(
        {"general": reader.policy.general, "general_null": reader.policy.general_null}
    )
    optim = torch.optim.AdamW(layers.parameters(), lr=0.001, weight_decay=0.005)
    prov = {
        "trainer": file_hash(Path(__file__)),
        "starting_reader": file_hash(base),
        "ordinary_fit": file_hash(EARLIER / "fit.pt"),
        "rehearsal": HASHES["fit"],
        "seed": 90811,
        "steps": STEPS,
        "architecture": file_hash(ROOT / "code/inheritance_reader.py"),
    }
    ck = folder / "last.pt"
    start = restore_checkpoint(ck, layers, optim, prov) if ck.exists() else 0
    for step in range(start + 1, STEPS + 1):
        rng = torch.Generator().manual_seed(prov["seed"] + step)
        idx = torch.cat(
            (
                torch.randint(n, (16,), generator=rng),
                n + torch.randint(m, (16,), generator=rng),
            )
        ).to(device)
        res = torch.cat(
            (layers["general_null"](mean[idx]).unsqueeze(1), layers["general"](h[idx])),
            1,
        ).transpose(1, 2)
        scores = old[idx] + res
        wanted = y[idx]
        valid = old[idx].gather(-1, wanted[:, :, None]).squeeze(-1) > -1000
        loss = F.cross_entropy(scores[valid], wanted[valid])
        optim.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(layers.parameters(), 1, error_if_nonfinite=True)
        optim.param_groups[0]["lr"] = 0.0001 + 0.0009 * (1 - step / STEPS)
        optim.step()
        if step % 500 == 0:
            save_checkpoint(ck, layers, optim, step, prov)
    saved["weights"] = reader.cpu().state_dict()
    atomic_save(saved, folder / "reader.pt")
    reader.to(device)
    if file_hash(REHEARSAL / "confirmation.pt") != HASHES["confirmation"]:
        raise ValueError("Changed retention bank")
    metrics = {}
    for name, path in (
        ("earlier", REHEARSAL / "confirmation.pt"),
        ("plain_and_daily", EARLIER / "development.pt"),
        ("paired", run / "development.pt"),
    ):
        rows = load(path)["rows"]
        metrics[name] = assess(reader, rows, device)["all"]
    write_json(
        ROOT / "results/inheritance-general.json",
        {
            "steps": STEPS,
            "examples_used": [n, m],
            "trainable": sum(p.numel() for p in layers.parameters()),
            "reader": file_hash(folder / "reader.pt"),
            "provenance": prov,
            "metrics": metrics,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    with (a.run / "general.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        fit(a.run, a.device)
        human(a.run, "general", a.run / "general/reader.pt", a.device)
