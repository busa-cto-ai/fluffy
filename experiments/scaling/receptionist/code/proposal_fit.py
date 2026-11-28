"""Fit and calibrate an accept/abstain decision on the span a frozen reader would return."""

import argparse
import fcntl
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from src.admission import file_hash

from .corpus import DAYS, FIELDS, ROOT, SERVICES, write_json
from .evidence import SpanPolicy, TextWorker, collate, label_bank
from .listener_review import read
from .proposal_data import DESIGN, WORDINGS, books
from .proposal_verifier import ProposalVerifier, proposal
from .reasoning_data import BASE
from .refine_voice import atomic_save
from .voice_text import UNKNOWN, reply


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def parent(cfg):
    path = Path(cfg["parent"])
    if file_hash(path) != cfg["sha256"]:
        raise ValueError("Unexpected reader weights")
    return load(path)


@torch.inference_mode()
def prepare(run, cfg, device):
    model = SpanPolicy.from_bundle(parent(cfg)).eval().to(device)
    worker = TextWorker("modern", device, directory=BASE / "modernbert")
    recipe = {
        str(p): file_hash(p)
        for p in (
            DESIGN,
            WORDINGS,
            Path(__file__),
            Path(__file__).with_name("proposal_data.py"),
            Path(__file__).with_name("proposal_verifier.py"),
            BASE / "modernbert/model.safetensors",
            BASE / "modernbert/tokenizer.json",
        )
    }
    for part in ("fit", "calibration", "development"):
        dest = run / (part + ".pt")
        if dest.exists():
            if load(dest)["recipe"] != recipe:
                raise ValueError("Cached teacher or proposals changed")
            continue
        rows = []
        for ep, site, day, field, versions in books(part):
            for text, keys in versions:
                x, g, offsets = worker.encode(
                    text, title=f"{SERVICES[site].capitalize()} visitor schedule"
                )
                row = label_bank(text, keys, x, g, offsets)
                xx, gg, y, dd, ff = collate([row], device)
                state = model.publish(xx, gg)
                scores, left, right = model(state, dd, ff)
                features, winner, l, r = proposal(state, scores, left, right)
                spans = torch.stack([winner, l, r], -1)
                exact = (spans == y).all(-1)[0].cpu()
                spans = spans[0].cpu().tolist()
                supported = y[0, :, 0].ge(0).cpu()
                values, renderable = [], []
                for (d, f), (_, a, b) in zip(
                    [(d, f) for d in range(len(DAYS)) for f in range(len(FIELDS))],
                    spans,
                    strict=True,
                ):
                    proposed = reply(f, text[offsets[a][0] : offsets[b][1]])
                    key = keys[d, f]
                    values.append(bool(key and proposed == reply(f, key["value"])))
                    renderable.append(proposed != UNKNOWN)
                if not torch.equal(
                    exact & ~torch.tensor(values), torch.zeros_like(exact)
                ):
                    raise ValueError("An exact span failed to render its own reply")
                rows.append(
                    dict(
                        x=features[0].cpu(),
                        exact=exact,
                        supported=supported,
                        correct=torch.tensor(values),
                        renderable=torch.tensor(renderable),
                        episode=ep,
                        target=day * len(FIELDS) + field,
                    )
                )
        tensors = {
            k: torch.stack([r[k] for r in rows])
            for k in ("x", "exact", "supported", "correct", "renderable")
        }
        for k in ("episode", "target"):
            tensors[k] = torch.tensor([r[k] for r in rows])
        atomic_save({"recipe": recipe, "data": tensors}, dest)
        print(part, len(rows), flush=True)


def measures(margin, data, threshold):
    accept = margin > threshold
    supported, correct = data["supported"], data["correct"]
    facts = accept & data["renderable"]
    matched = accept & correct
    absent_wrong = facts & ~supported
    target = data["target"][:, None]
    target_ok = (matched | (~supported & ~facts)).gather(1, target).reshape(-1, 4)
    return dict(
        supported=int(supported.sum()),
        correct=int(matched.sum()),
        exact=int((accept & data["exact"]).sum()),
        missing=int((~supported).sum()),
        wrong=int((facts & ~correct).sum()),
        missing_wrong=int(absent_wrong.sum()),
        target_correct_all_four=int(target_ok.all(-1).sum()),
        books=len(target_ok),
    )


@torch.no_grad()
def margins(model, data, device):
    joint = torch.eye(len(DAYS) * len(FIELDS), device=device)
    return torch.cat(
        [model.acceptance(x.to(device), joint).cpu() for x in data["x"].split(32)]
    )


def thresholds(scores, data):
    base = measures(data["x"][..., 0], data, 0)
    allowed = []
    for t in [i / 4 for i in range(-32, 33)] + [float(scores.max()) + 1]:
        m = measures(scores, data, t)
        if m["wrong"] <= base["wrong"] and m["missing_wrong"] <= base["missing_wrong"]:
            allowed.append((m["correct"], -m["wrong"], -abs(t), -t, t, m))
    *_, t, m = max(allowed, key=lambda x: x[:4])
    return t, m


def fit(run, cfg, device):
    data = {
        part: load(run / (part + ".pt"))["data"]
        for part in ("fit", "calibration", "development")
    }
    cal, dev = data["calibration"], data["development"]
    metric = {
        "parent": {
            k: measures(d["x"][..., 0], d, 0) for k, d in data.items() if k != "fit"
        }
    }
    t, m = thresholds(cal["x"][..., 0], cal)
    metric["threshold_only"] = {
        "threshold": t,
        "calibration": m,
        "development": measures(dev["x"][..., 0], dev, t),
    }
    training = data["fit"]
    x = training["x"].flatten(0, 1).to(device)
    labels = training["exact"].flatten().float().to(device)
    dim = len(DAYS) * len(FIELDS)
    joint = torch.eye(dim, device=device)
    origin = parent(cfg)
    for arm in cfg["arms"]:
        out = run / arm
        out.mkdir(exist_ok=True)
        torch.manual_seed(cfg["seed"])
        model = ProposalVerifier(origin["inputs"], arm).to(device)
        missing, unknown = model.load_state_dict(origin["weights"], strict=False)
        if unknown or set(missing) != {
            "verifier." + k for k in model.verifier.state_dict()
        }:
            raise ValueError("Incorrect warm start")
        optimizer = torch.optim.AdamW(model.verifier.parameters(), lr=0.0003)
        rng = torch.Generator(device="cpu").manual_seed(cfg["seed"])
        start = 0
        snap = out / "resume.pt"
        provenance = {
            "fit": file_hash(run / "fit.pt"),
            "design": file_hash(DESIGN),
            "arm": arm,
        }
        if snap.exists():
            saved = load(snap)
            if saved["provenance"] != provenance:
                raise ValueError("Different snapshot inputs")
            start = saved["step"]
            model.verifier.load_state_dict(saved["head"])
            optimizer.load_state_dict(saved["optimizer"])
            rng.set_state(saved["rng"])
        for step in range(start + 1, cfg["steps"] + 1):
            idx = torch.randint(len(x), (cfg["batch"],), generator=rng).to(device)
            logits = model.acceptance(x[idx], joint[idx % dim])
            loss = F.binary_cross_entropy_with_logits(logits, labels[idx])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            if step % cfg["snapshot_interval"] == 0:
                atomic_save(
                    dict(
                        step=step,
                        head=model.verifier.state_dict(),
                        optimizer=optimizer.state_dict(),
                        rng=rng.get_state(),
                        provenance=provenance,
                    ),
                    snap,
                )
        model.eval()
        t, m = thresholds(margins(model, cal, device), cal)
        metric[arm] = dict(
            threshold=t,
            calibration=m,
            development=measures(margins(model, dev, device), dev, t),
            trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
        )
        bundle = {
            **origin,
            "weights": model.cpu().state_dict(),
            "proposal_verifier": arm,
            "acceptance_threshold": t,
        }
        atomic_save(bundle, out / "reader.pt")
    write_json(
        ROOT / "results/proposal-verification-written.json",
        dict(
            design=file_hash(DESIGN),
            parent=cfg["sha256"],
            seed=cfg["seed"],
            steps=cfg["steps"],
            caches={k: file_hash(run / (k + ".pt")) for k in data},
            arms=metric,
        ),
    )
    print(json.dumps(metric), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    a.run.mkdir(exist_ok=True, parents=True)
    with (a.run / "fit.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        cfg = read(DESIGN)
        prepare(a.run, cfg, a.device)
        fit(a.run, cfg, a.device)
