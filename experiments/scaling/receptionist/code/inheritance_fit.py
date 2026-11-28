"""Train both policy editions in each batch alongside earlier handbook requests."""

import argparse
import fcntl
from copy import deepcopy
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from src.admission import file_hash
from src.checkpoint import restore_checkpoint, save_checkpoint

from .corpus import ROOT, write_json
from .default_rule_fit import HASHES, REHEARSAL
from .evidence import SpanPolicy, collate
from .governing_fit import assess
from .inheritance_data import DESIGN
from .inheritance_reader import InheritanceReader
from .listener_review import read
from .reasoning_data import BASE
from .refine_voice import atomic_save
from .weekday_states import load


@torch.no_grad()
def prepare(model, rows, device):
    feats, valid, parent, targets = [], [], [], []
    for r in rows:
        x, g, y, _, _ = collate([r], device)
        h, v, old, _, _ = model.context(x, g)
        feats.append(h[0])
        valid.append(v[0])
        parent.append(old[0].T)
        targets.append(y[0, :, 0] + 1)
    return (
        pad_sequence(feats, batch_first=True),
        pad_sequence(valid, batch_first=True),
        pad_sequence(parent, batch_first=True, padding_value=-1e4).transpose(1, 2),
        torch.stack(targets),
    )


def train(run, device):
    cfg = read(DESIGN)
    parent = load(BASE / "reader.pt")
    torch.manual_seed(cfg["seed"])
    model = InheritanceReader(parent["inputs"]).to(device)
    missing, unexpected = model.load_state_dict(parent["weights"], strict=False)
    if unexpected or any(not k.startswith("policy.") for k in missing):
        raise ValueError("Incompatible frozen reader")
    rowbank = load(run / "fit.pt")
    if (
        rowbank["provenance"]["design"] != file_hash(DESIGN)
        or file_hash(REHEARSAL / "fit.pt") != HASHES["fit"]
    ):
        raise ValueError("Training data changed")
    rows = rowbank["rows"]
    if len(rows) % 2 or not all(
        a["episode"] == b["episode"]
        and a["layout"] == b["layout"]
        and (a["permit"], b["permit"]) == (0, 1)
        for a, b in zip(rows[::2], rows[1::2], strict=True)
    ):
        raise ValueError("Training pairs are mismatched")
    old = load(REHEARSAL / "fit.pt")["rows"]
    bank = prepare(model, rows + old, device)
    inst = torch.tensor([r["policy_sentence"] for r in rows], device=device)
    mode = torch.tensor([r["permit"] for r in rows], device=device)
    anchors = torch.stack([r["anchors"] for r in rows]).to(device)
    pointers = torch.stack([r["pointers"] for r in rows]).to(device)
    flips = torch.stack([r["flips"] for r in rows]).to(device)
    n = len(rows)
    batch = cfg["batch"]
    pairs = 3 * batch // 8
    prov = {
        "design": file_hash(DESIGN),
        "data": file_hash(run / "fit.pt"),
        "rehearsal": HASHES["fit"],
        "parent": file_hash(BASE / "reader.pt"),
        "training": file_hash(Path(__file__)),
        "reader": file_hash(ROOT / "code/inheritance_reader.py"),
        "generator": rowbank["provenance"],
    }
    optim = torch.optim.AdamW(model.policy.parameters(), lr=0.0004, weight_decay=0.002)
    ck = run / "last.pt"
    start = restore_checkpoint(ck, model.policy, optim, prov) if ck.exists() else 0
    loss_history = (
        read(run / "training.json") if (run / "training.json").exists() else {}
    )
    for step in range(start + 1, cfg["steps"] + 1):
        rng = torch.Generator().manual_seed(cfg["seed"] + step)
        ix = torch.randint(n // 2, (pairs,), generator=rng) * 2
        ix = torch.stack((ix, ix + 1), -1).flatten().to(device)
        take = torch.cat(
            (
                ix,
                n
                + torch.randint(len(old), (batch - len(ix),), generator=rng).to(device),
            )
        )
        h, v, parent_logits, answers = (a[take] for a in bank)
        directive, permit, head, ptr, res = model.policy(h, v)
        k = len(ix)
        control_target = torch.cat((inst[ix], inst.new_zeros(batch - k)))
        loss = F.cross_entropy(directive, control_target) + F.cross_entropy(
            permit[:k], mode[ix]
        )
        loss = loss + F.cross_entropy(head[:k].flatten(0, 1), anchors[ix].flatten())
        p = ptr[:k].softmax(-1)
        # Give each existing rule and factual field supervision even when another rule overrides it.
        loss = loss + F.cross_entropy(ptr[:k].flatten(0, 2), pointers[ix].flatten())
        # Train the routed final outcome using soft existence, permission, and pointer-null probability.
        exists = 1 - head[:k].softmax(-1)[:, :, 0]
        generic = p[:, 0].clone() * exists[:, 0, None, None]
        generic[:, :, 0] += 1 - exists[:, 0, None]
        specific = p[:, 1:]
        eligible = permit[:k].softmax(-1)[:, 1, None, None] * specific[:, :, :, 0]
        specific = torch.cat(
            (specific[:, :, :, :1] - eligible.unsqueeze(-1), specific[:, :, :, 1:]), -1
        )
        day = exists[:, 1:, None]
        output = (
            day[:, :, :, None] * specific
            + (1 - day + day * eligible)[:, :, :, None] * generic[:, None]
        )
        by_request = F.nll_loss(
            output.flatten(1, 2).clamp_min(1e-12).log().transpose(1, 2),
            answers[:k],
            reduction="none",
        )
        loss = loss + (by_request * (1 + 3 * flips[ix])).mean()
        legacy = parent_logits[k:] + res[k:]
        y = answers[k:]
        attainable = parent_logits[k:].gather(-1, y.unsqueeze(-1)).squeeze(-1) > -1000
        if attainable.any():
            loss = loss + F.cross_entropy(legacy[attainable], y[attainable])
        optim.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            model.policy.parameters(), 1, error_if_nonfinite=True
        )
        optim.param_groups[0]["lr"] = 0.00003 + 0.00037 * (1 - step / cfg["steps"])
        optim.step()
        if step % cfg["checkpoint_interval"] == 0:
            save_checkpoint(ck, model.policy, optim, step, prov)
            loss_history[str(step)] = round(float(loss.detach()), 5)
            write_json(run / "training.json", loss_history)
    exp = deepcopy(parent)
    exp["inheritance_reader"] = True
    exp["weights"] = model.cpu().state_dict()
    atomic_save(exp, run / "reader.pt")


@torch.inference_mode()
def evaluate(run, device):
    data = load(run / "development.pt")["rows"]
    if file_hash(REHEARSAL / "confirmation.pt") != HASHES["confirmation"]:
        raise ValueError("Earlier confirmation set changed")
    earlier = load(REHEARSAL / "confirmation.pt")["rows"]
    out = {}
    for name, path in (
        ("parent", BASE / "reader.pt"),
        ("permission_disabled", run / "reader.pt"),
        ("learned", run / "reader.pt"),
    ):
        model = SpanPolicy.from_bundle(load(path)).to(device).eval()
        if name == "permission_disabled":
            model.disable_permission = True
        scores = assess(model, data, device)
        pairs = {
            "changed_requests": 0,
            "strict_null": 0,
            "inherited_exact": 0,
            "both": 0,
            "both_by_layout": {},
        }
        modes = 0
        for a, b in zip(data[::2], data[1::2], strict=True):
            ix = a["flips"].nonzero().flatten()
            states = []
            for row in (a, b):
                x, g, y, d, f = collate([row], device)
                if name != "parent":
                    feat, v, *_ = model.context(x, g)
                    directive, permission, *_ = model.policy(feat, v)
                    modes += int(
                        directive.argmax(-1) > 0
                        and permission.argmax(-1) == row["permit"]
                    )
                bank = model.publish(x, g)
                match = []
                for i in ix.tolist():
                    span = model.extract(
                        bank,
                        d[:, i : i + 1],
                        f[:, i : i + 1],
                        row["body"],
                        row["offsets"],
                    )
                    _, first, last = y[0, i].tolist()
                    expected = (
                        None
                        if first < 0
                        else [row["offsets"][first][0], row["offsets"][last][1]]
                    )
                    match.append((list(span["span"]) if span else None) == expected)
                states.append(match)
            strict, inherit = states
            hit = sum(s and i for s, i in zip(strict, inherit, strict=True))
            pairs["changed_requests"] += len(ix)
            pairs["strict_null"] += sum(strict)
            pairs["inherited_exact"] += sum(inherit)
            pairs["both"] += hit
            counts = pairs["both_by_layout"].setdefault(a["layout"], [0, 0])
            counts[0] += hit
            counts[1] += len(ix)
        out[name] = {
            "reader": file_hash(path),
            "pairs": pairs,
            "development": scores["all"],
            "retention": assess(model, earlier, device)["all"],
        }
        if name != "parent":
            out[name].update(
                mode_correct=modes,
                editions=len(data),
                trainable=sum(p.numel() for p in model.policy.parameters()),
            )
    write_json(ROOT / "results/inheritance-reader.json", out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    with (a.run / "fit.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        train(a.run, a.device)
        evaluate(a.run, a.device)
