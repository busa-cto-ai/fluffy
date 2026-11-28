"""Continue only the sentence classifiers, with identical update budgets and draws."""

import argparse
import fcntl
from pathlib import Path

import torch
from torch.nn import functional as F

from src.admission import file_hash
from src.checkpoint import restore_checkpoint, save_checkpoint

from .binding_fit import features
from .corpus import ROOT, write_json
from .evidence import SpanPolicy
from .field_binding_data import PRIOR
from .listener_review import read
from .placement_data import DESIGN
from .recorded_fields import READER
from .refine_voice import atomic_save
from .weekday_states import load

ARMS = ("repeat", "paired")


def fit(run, arm, device):
    cfg = read(DESIGN)
    bank = load(run / "notice-means.pt")
    x = bank["means"].to(device, dtype=torch.float32)
    roles = bank["status"].to(device)
    field_ids = torch.arange(len(roles), device=device) % 3
    directory = READER.parents[1]
    old, bg, fields, status = features(directory, device)
    bundle = load(READER)
    head = SpanPolicy.from_bundle(bundle).binding.to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.0003, weight_decay=0.005)
    prov = {
        "arm": arm,
        "reader": file_hash(READER),
        "bank": file_hash(run / "notice-means.pt"),
        "trainer": file_hash(Path(__file__)),
        "protocol": file_hash(DESIGN),
        "rehearsal": file_hash(directory / "authority-fit.pt"),
        "background": file_hash(PRIOR / "features.pt"),
    }
    folder = run / arm
    folder.mkdir(exist_ok=True)
    checkpoint = folder / "last.pt"
    step0 = (
        restore_checkpoint(checkpoint, head, optimizer, prov)
        if checkpoint.exists()
        else 0
    )
    losses = []
    for step in range(step0 + 1, cfg["updates"] + 1):
        rng = torch.Generator().manual_seed(cfg["seed"] + step)
        i, j, k = (
            torch.randint(n, (48,), generator=rng).to(device)
            for n in (len(x), len(old), len(bg))
        )
        positive = torch.cat((x[i, 0], x[i, int(arm == "paired")], old[j]))
        loss = F.cross_entropy(
            head.field(positive), torch.cat((field_ids[i], field_ids[i], fields[j]))
        )
        loss += F.cross_entropy(
            head.status(torch.cat((positive, bg[k]))),
            torch.cat((roles[i], roles[i], status[j], torch.zeros_like(k))),
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1, error_if_nonfinite=True)
        optimizer.param_groups[0]["lr"] = 0.00003 + 0.00027 * (
            1 - step / cfg["updates"]
        )
        optimizer.step()
        if step % 500 == 0:
            save_checkpoint(checkpoint, head, optimizer, step, prov)
            losses.append([step, float(loss.detach())])
    weights = bundle["weights"].copy()
    weights.update({"binding." + k: v for k, v in head.cpu().state_dict().items()})
    dest = folder / "reader.pt"
    if not dest.exists():
        atomic_save(bundle | {"weights": weights}, dest)
    exported = load(dest)
    if weights.keys() != exported["weights"].keys() or any(
        not torch.equal(v, exported["weights"][k]) for k, v in weights.items()
    ):
        raise ValueError("Reader export differs from the completed fit")
    changed = [
        k for k, v in bundle["weights"].items() if not torch.equal(v, weights[k])
    ]
    if set(changed) != {"binding." + k for k in head.state_dict()}:
        raise ValueError("Unexpected changed parameters")
    log = folder / "loss.json"
    old_log = read(log) if log.exists() else []
    write_json(log, [entry for entry in old_log if entry[0] <= step0] + losses)
    write_json(
        ROOT / f"results/authority-placement-fit-{arm}.json",
        {
            "provenance": prov,
            "updates": cfg["updates"],
            "sampling": "48 new sentence pairs, 48 prior positives, 48 background",
            "trainable_parameters": sum(p.numel() for p in head.parameters()),
            "changed": changed,
            "reader": file_hash(dest),
            "checkpoint_step": load(checkpoint)["step"],
            "training_books": cfg["training_books"],
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("arm", choices=ARMS)
    p.add_argument("--device", default="cpu")
    a = p.parse_args()
    with (a.run / (a.arm + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        fit(a.run, a.arm, a.device)
