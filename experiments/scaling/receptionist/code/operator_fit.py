"""Train matched direct and factored permission readouts and evaluate complete quartets."""

import argparse
import fcntl
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from src.admission import file_hash
from src.checkpoint import restore_checkpoint, save_checkpoint

from .corpus import ROOT, write_json
from .evidence import SpanPolicy
from .listener_review import read
from .operator_data import DESIGN, PARTS
from .operator_reader import OperatorHead
from .refine_voice import atomic_save
from .weekday_states import load

PARENT = Path("runs/receptionist-inheritance-01/wording/reader.pt")


def train(run, kind, device):
    folder = run / kind
    folder.mkdir(exist_ok=True)
    cfg = read(DESIGN)
    seed = cfg["seed"]
    torch.manual_seed(seed)
    saved = load(PARENT)
    if (
        file_hash(PARENT)
        != read(ROOT / "results/inheritance-language.json")["wording"]["reader"]
    ):
        raise ValueError("Unmatched parent reader")
    data = load(run / "fit.pt")
    if (
        data["provenance"]["study"] != file_hash(DESIGN)
        or data["provenance"]["split"] != "fit"
    ):
        raise ValueError("Unmatched training bank")
    rows = data["rows"]
    for i in range(0, len(rows), 5):
        if [r["allow"] for r in rows[i : i + 5]] != [1, 0, 0, 1, -1] or len(
            {r["episode"] for r in rows[i : i + 5]}
        ) != 1:
            raise ValueError("Unpaired training rows")

    def padded(key, pad=0):
        return pad_sequence(
            [r[key] for r in rows], batch_first=True, padding_value=pad
        ).to(device)

    x = padded("x")
    g = padded("g", -1)
    masks = torch.stack((padded("verb_mask"), padded("modifier_mask")), 1)
    labels = torch.tensor(
        [[r[k] for k in ("sentence", "allow", "op", "neg")] for r in rows],
        device=device,
    )
    head = OperatorHead(saved["inputs"], kind).to(device)
    optim = torch.optim.AdamW(head.parameters(), lr=0.0005, weight_decay=0.005)
    prov = {
        "data": file_hash(run / "fit.pt"),
        "design": file_hash(DESIGN),
        "parent": file_hash(PARENT),
        "trainer": file_hash(Path(__file__)),
        "module": file_hash(ROOT / "code/operator_reader.py"),
        "kind": kind,
    }
    ck = folder / "last.pt"
    start = restore_checkpoint(ck, head, optim, prov) if ck.exists() else 0
    for step in range(start + 1, cfg["updates"] + 1):
        rng = torch.Generator().manual_seed(seed + step)
        groups = torch.randint(
            len(rows) // 5, (cfg["batch_quartets"],), generator=rng
        ).to(device)
        ix = (5 * groups[:, None] + torch.arange(5, device=device)).flatten()
        y = labels[ix]
        pos = y[:, 0] >= 0
        loc, att, decision, factors = head(x[ix].float(), g[ix], sentence=y[:, 0])
        loss = F.cross_entropy(loc, y[:, 0] + 1) + F.cross_entropy(
            decision[pos], y[pos, 1]
        )
        # Allow all BPE pieces within a labeled word to share attention.
        mass = att[pos].log_softmax(-1).masked_fill(~masks[ix][pos], -1e4).logsumexp(-1)
        loss = loss - mass.mean()
        if factors is not None:
            loss = loss + F.cross_entropy(
                factors[pos].flatten(0, 1), y[pos, 2:].flatten()
            )
        optim.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1, error_if_nonfinite=True)
        optim.param_groups[0]["lr"] = 0.00004 + 0.00046 * (1 - step / cfg["updates"])
        optim.step()
        if step % 500 == 0:
            save_checkpoint(ck, head, optim, step, prov)
    saved["operator_head"] = kind
    saved["weights"].update(
        {"operator." + k: v for k, v in head.cpu().state_dict().items()}
    )
    atomic_save(saved, folder / "reader.pt")


@torch.inference_mode()
def evaluate(run, device):
    out = {}
    for arm, path in (
        ("parent", PARENT),
        ("direct", run / "direct/reader.pt"),
        ("factored", run / "factored/reader.pt"),
    ):
        reader = SpanPolicy.from_bundle(load(path)).to(device).eval()
        stats = {}
        for part in PARTS[1:]:
            rows = load(run / (part + ".pt"))["rows"]
            groups = {}
            metrics = {
                "editions": 0,
                "directive": 0,
                "mode": 0,
                "span": 0,
                "oracle_span": 0,
                "controls": 0,
                "adapter_off": 0,
                "verb_sign": 0,
                "modifier_sign": 0,
            }
            for r in rows:
                x = r["x"].float()[None].to(device)
                g = r["g"][None].to(device)
                feat, valid, old, left, right = reader.context(x, g)
                directive, permit, anchors, ptr, res = reader.policy(feat, valid)
                if arm != "parent":
                    loc, _, perm, factors = reader.operator(x, g)
                    active = bool(loc.argmax(-1) > 0)
                    if active:
                        directive, permit = loc, perm
                if r["sentence"] < 0:
                    metrics["controls"] += 1
                    if arm != "parent":
                        metrics["adapter_off"] += not active
                    continue
                d = F.one_hot(torch.tensor([[r["day"]]], device=device), 5).float()
                f = F.one_hot(torch.tensor([[r["field"]]], device=device), 3).float()
                val = r["value"]
                a = r["body"].index(val)
                expected = (
                    {"value": val, "span": (a, a + len(val))} if r["allow"] else None
                )
                mode = (
                    int(directive.argmax(-1)) == r["sentence"] + 1
                    and int(permit.argmax(-1)) == r["allow"]
                )
                metrics["editions"] += 1
                metrics["directive"] += int(directive.argmax(-1)) == r["sentence"] + 1
                metrics["mode"] += mode
                if arm == "factored":
                    metrics["verb_sign"] += int(factors[0, 0].argmax()) == r["op"]
                    metrics["modifier_sign"] += int(factors[0, 1].argmax()) == r["neg"]
                group = groups.setdefault(
                    r["episode"], {"mode": True, "span": True, "oracle_span": True}
                )
                group["mode"] &= mode
                for key in ("span", "oracle_span"):
                    if key == "oracle_span":
                        directive = F.one_hot(
                            torch.tensor([r["sentence"] + 1], device=device),
                            directive.shape[-1],
                        ).float()
                        permit = F.one_hot(
                            torch.tensor([r["allow"]], device=device), 2
                        ).float()
                    scores = reader.policy.resolve(
                        (directive, permit, anchors, ptr, res), old
                    )
                    bank = (scores.transpose(1, 2), left, right, valid, g)
                    z = reader.extract(bank, d, f, r["body"], r["offsets"])
                    hit = (dict(z, span=tuple(z["span"])) if z else None) == expected
                    metrics[key] += hit
                    group[key] &= hit
            metrics["quartets"] = len(groups)
            for k in ("mode", "span", "oracle_span"):
                metrics["quartet_" + k] = sum(r[k] for r in groups.values())
            stats[part] = metrics
        out[arm] = {"reader": file_hash(path), "results": stats}
        if arm != "parent":
            out[arm]["trainable"] = sum(p.numel() for p in reader.operator.parameters())
    write_json(ROOT / "results/operator-written.json", out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("task", choices=("direct", "factored", "evaluate"))
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    with (a.run / (a.task + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if a.task == "evaluate":
            evaluate(a.run, a.device)
        else:
            train(a.run, a.task, a.device)
