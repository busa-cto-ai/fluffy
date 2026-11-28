"""Compare four and twenty-four edition descriptions at matched content and training exposure."""

import argparse
import fcntl
import math
import random
from pathlib import Path

import torch
from torch.nn import functional as F

from src.admission import file_hash
from src.checkpoint import restore_checkpoint, save_checkpoint

from .corpus import ROOT, write_json
from .evidence import SpanPolicy
from .fact_rank_fit import PARENT, REHEARSAL, Bank, score
from .listener_review import read
from .refine_voice import atomic_save
from .wording_scale_data import DESIGN


def load_rows(path, expected_part):
    obj = torch.load(path, weights_only=True, map_location="cpu")
    if (
        obj["provenance"]["design"] != file_hash(DESIGN)
        or obj["provenance"]["part"] != expected_part
    ):
        raise ValueError("Unexpected example partition")
    if obj["provenance"]["arm"] != (path.stem if expected_part == "fit" else None):
        raise ValueError("Wrong wording treatment")
    return obj["rows"]


def retention(part):
    path = REHEARSAL / f"rehearsal-banks/{part}.pt"
    hashes = read(ROOT / "results/status-alignment-development.json")["training"][
        "banks"
    ]
    if file_hash(path) != hashes[part + "_retention"]:
        raise ValueError("Unexpected retention examples")
    rows = torch.load(path, map_location="cpu", weights_only=True)["rows"]
    return {k: [r for r in rows if r["family"] == k] for k in ("ordinary", "archive")}


@torch.no_grad()
def calibration(model, bank):
    return {
        key: score(bank.logits(model, idx), bank, idx, paired=(key == "revision"))
        for key, idx in bank.indices.items()
    }


def fit(run, name, original, inputs, calibration_bank, device):
    cfg = read(DESIGN)
    folder = run / name
    folder.mkdir(exist_ok=True)
    torch.manual_seed(cfg["seed"])
    model = SpanPolicy.from_bundle(original).to(device)
    params = {k: v for k, v in model.named_parameters() if v.requires_grad}
    if not params or any(not k.startswith("rank_facts.") for k in params):
        raise ValueError("Only the existing sentence ranking head may be updated")
    opt = torch.optim.AdamW(params.values(), lr=0.00015)
    prov = {
        "design": file_hash(DESIGN),
        "trainer": file_hash(Path(__file__)),
        "starting_reader": cfg["reader_sha256"],
        "features": file_hash(run / (name + ".pt")),
        "calibration": file_hash(run / "calibration.pt"),
        "trainable": sum(p.numel() for p in params.values()),
        "arm": name,
    }
    last = folder / "last.pt"
    start = restore_checkpoint(last, model, opt, prov) if last.exists() else 0
    curve = folder / "curve.json"
    history = (
        [r for r in read(curve)["history"] if r["step"] <= start]
        if start
        else [{"step": 0, **calibration(model, calibration_bank)}]
    )
    ids = inputs.indices["revision"]
    for step in range(start + 1, cfg["steps"] + 1):
        rng = random.Random(cfg["seed"] + step)
        batch = []
        for j in rng.sample(range(len(ids) // 2), 8):
            batch.extend(ids[2 * j : 2 * j + 2])
        for fam in ("ordinary", "archive"):
            batch.extend(rng.sample(inputs.indices[fam], 4))
        logits = inputs.logits(model, batch)[:, :, 1:]
        loss = F.cross_entropy(
            logits.flatten(0, 1), inputs.target[batch].flatten(), ignore_index=-1
        )
        opt.param_groups[0]["lr"] = (
            0.000015 + 0.000135 * (1 + math.cos(math.pi * step / cfg["steps"])) / 2
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params.values(), 1, error_if_nonfinite=True)
        opt.step()
        if step % cfg["interval"] == 0:
            history.append({"step": step, **calibration(model, calibration_bank)})
            tmp = curve.with_suffix(".tmp")
            write_json(tmp, {"provenance": prov, "history": history})
            tmp.replace(curve)
            save_checkpoint(last, model, opt, step, prov)
    if history[-1]["step"] != cfg["steps"]:
        raise ValueError("Training did not reach its specified endpoint")
    for key, weight in original["weights"].items():
        if key not in params and not torch.equal(model.state_dict()[key].cpu(), weight):
            raise ValueError("A frozen weight changed")
    dest = folder / "reader.pt"
    if dest.exists():
        saved = torch.load(dest, weights_only=True, map_location="cpu")
        if saved["wording_scale"] != prov or any(
            not torch.equal(saved["weights"][k], v.cpu())
            for k, v in model.state_dict().items()
        ):
            raise ValueError("Existing endpoint differs from resumed model")
    else:
        atomic_save(
            {**original, "wording_scale": prov, "weights": model.state_dict()}, dest
        )


def train(run, device):
    cfg = read(DESIGN)
    path = Path(cfg["reader"])
    if (
        file_hash(path) != cfg["reader_sha256"]
        or file_hash(PARENT) != read(ROOT / "data/fact-ranking.json")["parent"]
    ):
        raise ValueError("Unexpected starting or pre-ranking model")
    original = torch.load(path, weights_only=True, map_location="cpu")
    pre = torch.load(PARENT, weights_only=True, map_location="cpu")
    if any(
        not torch.equal(v, original["weights"][k]) for k, v in pre["weights"].items()
    ):
        raise ValueError(
            "Cached base logits must come from the frozen pre-ranking reader"
        )
    base = SpanPolicy.from_bundle(pre).eval().to(device)
    cal = Bank(
        base,
        {
            "revision": load_rows(run / "calibration.pt", "calibration"),
            **retention("calibration"),
        },
        device,
    )
    existing = retention("fit")
    for name in ("narrow", "varied"):
        fit_rows = load_rows(run / (name + ".pt"), "fit")
        bank = Bank(base, {"revision": fit_rows, **existing}, device)
        fit(run, name, original, bank, cal, device)
        del fit_rows, bank


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    with (a.run / "fit.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        train(a.run, a.device)
