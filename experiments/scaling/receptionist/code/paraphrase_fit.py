"""Train the same sentence ranker with paired supervision or an extra agreement loss."""

import argparse
import fcntl
import math
import random
from pathlib import Path

import torch
from torch.nn import functional as F

from src.admission import file_hash

from .corpus import write_json
from .evidence import SpanPolicy
from .fact_rank_fit import PARENT, Bank
from .listener_review import read
from .paraphrase_data import DESIGN, PREVIOUS
from .refine_voice import atomic_save
from .wording_scale_fit import calibration, retention


def load(run, part):
    path = run / (part + ".pt")
    obj = torch.load(path, weights_only=True, map_location="cpu")
    cfg = read(DESIGN)
    if (
        obj["provenance"]["design"] != file_hash(DESIGN)
        or obj["provenance"]["part"] != part
    ):
        raise ValueError("Wording inventory changed")
    rows = obj["rows"]
    if len(rows) != cfg[part]["count"] * 4 or len(obj["manifest"]) != len(rows):
        raise ValueError("Incomplete passage cache")
    for i in range(0, len(rows), 4):
        book = rows[i : i + 4]
        if [(r["episode"], r["view"], r["revision"]) for r in book] != [
            (cfg[part]["first"] + i // 4, w, e) for w in range(2) for e in range(2)
        ]:
            raise ValueError(
                "Wordings and revisions have lost their physical correspondence"
            )
    return obj


def symmetric_kl(logits, labels, temperature):
    """Compare two views of one supported request, preserving the revision dimension."""
    grouped = logits.reshape(-1, 2, 2, *logits.shape[-2:])
    support = labels.reshape(-1, 2, 2, labels.size(-1)) >= 0
    if not torch.equal(support[:, 0], support[:, 1]):
        raise ValueError("A paraphrase changed support")
    a, b = (grouped[:, k] / temperature for k in range(2))
    log_a, log_b = a.log_softmax(-1), b.log_softmax(-1)
    # exp(log_prob) is zero at the shared padding positions.
    divergence = ((log_a.exp() - log_b.exp()) * (log_a - log_b)).sum(-1)
    return 0.5 * temperature**2 * divergence[support[:, 0]].mean()


@torch.no_grad()
def curve_point(model, bank, step):
    model.eval()
    result = calibration(model, bank)
    ids = bank.indices["revision"]
    target = bank.target[ids]
    predicted = bank.logits(model, ids).argmax(-1) - 1
    complete = (
        ((target >= 0) & (predicted == target) & bank.bounds[ids])
        .reshape(-1, 4, target.size(1))
        .all(1)
    )
    result["all_four_supported_exact"] = int(complete.sum())
    return {"step": step, **result}


def train_arm(run, arm, seed, original, train, cal, hashes, device):
    cfg = read(DESIGN)
    folder = run / f"{arm}-{seed}"
    folder.mkdir(exist_ok=True)
    model = SpanPolicy.from_bundle(original).to(device)
    params = {k: p for k, p in model.named_parameters() if p.requires_grad}
    if not params or any(not k.startswith("rank_facts.") for k in params):
        raise ValueError("Expected only the fact ranker to train")
    opt = torch.optim.AdamW(params.values(), lr=0.00015)
    prov = {
        "arm": arm,
        "seed": seed,
        "design": file_hash(DESIGN),
        "trainer": file_hash(Path(__file__)),
        "reader": read(PREVIOUS)["reader_sha256"],
        "banks": hashes,
        "parameters": sum(p.numel() for p in params.values()),
    }
    last = folder / "last.pt"
    if last.exists():
        state = torch.load(last, weights_only=True, map_location="cpu")
        if state["provenance"] != prov:
            raise ValueError("Resume requires identical inputs")
        start, history = state["step"], state["history"]
        model.load_state_dict(state["weights"])
        opt.load_state_dict(state["optimizer"])
    else:
        start, history = 0, [curve_point(model, cal, 0)]
    books = len(train.indices["revision"]) // 4
    for step in range(start + 1, cfg["steps"] + 1):
        rng = random.Random(seed + step)
        batch = [4 * i + k for i in rng.sample(range(books), 4) for k in range(4)]
        for family in ("ordinary", "archive"):
            batch.extend(rng.sample(train.indices[family], 4))
        model.train()
        logits = train.logits(model, batch)[:, :, 1:]
        y = train.target[batch]
        loss = F.cross_entropy(logits.flatten(0, 1), y.flatten(), ignore_index=-1)
        if arm == "agreement":
            loss = loss + cfg["agreement_weight"] * symmetric_kl(
                logits[:16], y[:16], cfg["temperature"]
            )
        opt.param_groups[0]["lr"] = (
            0.000015 + 0.000135 * (1 + math.cos(math.pi * step / cfg["steps"])) / 2
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params.values(), 1, error_if_nonfinite=True)
        opt.step()
        if step % cfg["interval"] == 0:
            history.append(curve_point(model, cal, step))
            atomic_save(
                {
                    "provenance": prov,
                    "step": step,
                    "history": history,
                    "weights": model.state_dict(),
                    "optimizer": opt.state_dict(),
                },
                last,
            )
    if history[-1]["step"] != cfg["steps"]:
        raise ValueError("Incomplete reader fit")
    for k, v in model.state_dict().items():
        if k not in params and not torch.equal(v.cpu(), original["weights"][k]):
            raise ValueError("An upstream or token-boundary weight changed")
    path = folder / "reader.pt"
    if path.exists():
        old = torch.load(path, weights_only=True, map_location="cpu")
        if old["paraphrase"] != prov or any(
            not torch.equal(v.cpu(), old["weights"][k])
            for k, v in model.state_dict().items()
        ):
            raise ValueError("Existing endpoint differs from the resumed run")
    else:
        atomic_save(
            {**original, "weights": model.state_dict(), "paraphrase": prov}, path
        )
    write_json(
        folder / "curve.json",
        {"provenance": prov, "weights": file_hash(path), "history": history},
    )


def train(run, device, seed):
    cfg = read(PREVIOUS)
    weight = Path(cfg["reader"])
    if file_hash(weight) != cfg["reader_sha256"]:
        raise ValueError("Wrong initial fact ranker")
    original = torch.load(weight, weights_only=True, map_location="cpu")
    pre = torch.load(PARENT, weights_only=True, map_location="cpu")
    if any(
        not torch.equal(v, original["weights"][k]) for k, v in pre["weights"].items()
    ):
        raise ValueError("Cached base scores differ from the frozen reader")
    base = SpanPolicy.from_bundle(pre).eval().to(device)
    banks = {}
    hashes = {}
    for part in ("fit", "calibration"):
        obj = load(run, part)
        banks[part] = Bank(base, {"revision": obj["rows"], **retention(part)}, device)
        hashes[part] = file_hash(run / (part + ".pt"))
        del obj
    if seed not in read(DESIGN)["seeds"]:
        raise ValueError("Unknown training seed")
    for arm in ("supervised", "agreement"):
        torch.manual_seed(seed)
        train_arm(
            run, arm, seed, original, banks["fit"], banks["calibration"], hashes, device
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("seed", type=int)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    with (a.run / f"training-{a.seed}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        train(a.run, a.device, a.seed)
