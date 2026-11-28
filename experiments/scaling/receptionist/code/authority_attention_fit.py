"""Fit matched authority classifiers with uniform or learnable within-sentence pooling."""

import argparse
import fcntl
from pathlib import Path

import torch
from torch.nn import functional as F

from src.admission import file_hash
from src.checkpoint import restore_checkpoint, save_checkpoint

from .authority_attention_data import DESIGN, START, design
from .binding_reader import BindingHead
from .corpus import ROOT, write_json
from .evidence import SpanPolicy
from .refine_voice import atomic_save
from .weekday_states import load

ARMS = ("plain-mean", "plain-attention", "composed-mean", "composed-attention")


class SentenceBank:
    def __init__(self, data, device, attention):
        self.x = data["x"].to(device)
        self.y = data["y"].to(device)
        self.mask = (
            torch.arange(self.x.size(1), device=device)[None]
            < data["lengths"].to(device)[:, None]
        )
        self.means = None
        if not attention:
            self.means = torch.cat(
                [
                    (x.float() * mask[:, :, None]).sum(1) / mask.sum(1, keepdim=True)
                    for x, mask in zip(
                        self.x.split(256), self.mask.split(256), strict=True
                    )
                ]
            )
            self.x = None

    def get(self, head, indices):
        if self.means is not None:
            return self.means[indices], self.y[indices]
        return head.pool_authority(self.x[indices].float(), self.mask[indices, None])[
            :, 0
        ], self.y[indices]


def fit(run, arm, device):
    corpus, pooling = arm.split("-")
    attention = pooling == "attention"
    cfg = design()
    bundle = load(START)
    head = BindingHead(bundle["inputs"], token_authority=attention).to(device)
    initial = SpanPolicy.from_bundle(bundle).binding
    head.field.load_state_dict(initial.field.state_dict())
    head.field.requires_grad_(False)
    head.status.load_state_dict(initial.status.state_dict())
    active = [p for p in head.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(active, lr=0.0003, weight_decay=0.005)
    prov = {
        k: file_hash(p)
        for k, p in {
            "parent": START,
            "data": run / (corpus + ".pt"),
            "plain": run / "plain.pt",
            "older": run / "rehearsal.pt",
            "trainer": Path(__file__),
            "head": ROOT / "code/binding_reader.py",
            "design": DESIGN,
        }.items()
    } | {"arm": arm}
    main = SentenceBank(load(run / (corpus + ".pt")), device, attention)
    plain = (
        main
        if corpus == "plain"
        else SentenceBank(load(run / "plain.pt"), device, attention)
    )
    data = load(run / "rehearsal.pt")
    old = SentenceBank(data["old"], device, attention)
    bg = SentenceBank(data["background"], device, attention)
    folder = run / arm
    folder.mkdir(exist_ok=True)
    ck = folder / "last.pt"
    start = restore_checkpoint(ck, head, opt, prov) if ck.exists() else 0
    for step in range(start + 1, cfg["updates"] + 1):
        rng = torch.Generator().manual_seed(cfg["seed"] + step)
        books = torch.randint(cfg["train_books"], (16,), generator=rng)
        target = (books[:, None] * 12 + torch.arange(4) * 3).flatten()
        items = [
            (main, target),
            (plain, torch.randint(len(plain.y), (40,), generator=rng)),
            (old, torch.randint(len(old.y), (32,), generator=rng)),
            (bg, torch.randint(len(bg.y), (32,), generator=rng)),
        ]
        vectors, roles = zip(
            *(bank.get(head, ids.to(device)) for bank, ids in items), strict=True
        )
        logits = head.status(torch.cat(vectors))
        loss = F.cross_entropy(logits, torch.cat(roles))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(active, 1, error_if_nonfinite=True)
        opt.param_groups[0]["lr"] = 0.00003 + 0.00027 * (1 - step / cfg["updates"])
        opt.step()
        if step % 500 == 0:
            save_checkpoint(ck, head, opt, step, prov)
    weights = bundle["weights"] | {
        "binding." + k: v for k, v in head.cpu().state_dict().items()
    }
    changed = [
        k
        for k, v in weights.items()
        if k not in bundle["weights"] or not torch.equal(v, bundle["weights"][k])
    ]
    if set(changed) != {
        "binding." + k for k, p in head.named_parameters() if p.requires_grad
    }:
        raise ValueError("Unexpected changed weights")
    exported = bundle | {"weights": weights}
    if attention:
        exported["token_authority"] = True
    dest = folder / "reader.pt"
    if not dest.exists():
        atomic_save(exported, dest)
    restored = SpanPolicy.from_bundle(load(dest))
    if restored.state_dict().keys() != weights.keys() or any(
        not torch.equal(v, weights[k]) for k, v in restored.state_dict().items()
    ):
        raise ValueError("Reader export changed")
    write_json(
        ROOT / f"results/authority-attention-fit-{arm}.json",
        {
            "provenance": prov,
            "trainable": sum(p.numel() for p in active),
            "reader": file_hash(dest),
            "step": load(ck)["step"],
            "changed": changed,
        },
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
