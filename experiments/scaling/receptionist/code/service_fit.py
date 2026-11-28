"""Compare two matched, checkpointed support heads on identical proposed occurrences."""

import argparse
import fcntl
import hashlib
from pathlib import Path

import torch
from torch.nn import functional as F

from src.admission import file_hash
from src.checkpoint import restore_checkpoint, save_checkpoint

from .corpus import ROOT, write_json
from .evidence import SpanPolicy, TextWorker
from .reasoning_data import BASE
from .refine_voice import atomic_save
from .service_pairs import examples
from .service_reader import (
    ASSETS,
    Entailment,
    ServiceBank,
    SupportHead,
    inputs,
    propose,
)
from .weekday_states import load

RANGE = Path("runs/receptionist-clock-range-01/ranges/reader.pt")
FRESH = ROOT.parents[2] / "datasets/receptionist-v1/service-entailment.json"
RANGE_SHA = "51095f144c418e3b3889bcf1a8b3039cecc29335212cf6e10cb2933f56f68ef2"
FRESH_SHA = "7713632db90a35e6449389e5641c615ac3ddf928f315c9672515ad1326704e18"
STEPS = 6000


def signature():
    code = Path(__file__).parent
    return {
        str(p): file_hash(p)
        for p in [
            RANGE,
            FRESH,
            code / "service_pairs.py",
            code / "service_reader.py",
            code / "service_fit.py",
            code / "range_data.py",
            code / "range_scope.py",
            code / "range_reader.py",
            BASE / "modernbert/model.safetensors",
            BASE / "modernbert/tokenizer.json",
            ASSETS / "tokenizer.json",
            ASSETS / "tokenizer_config.json",
            ASSETS / "config.json",
            ASSETS / "model.safetensors",
        ]
    }


@torch.inference_mode()
def collect(split, worker, parent, nli, device):
    vectors = {"context": [], "nli": []}
    labels, queries, docs = [], [], set()
    for body, gold, day, family in examples(split):
        docs.add(hashlib.sha256(body.encode()).hexdigest())
        x, g, offsets = worker.encode(body, "Visitor schedule")
        base = parent.publish(x.to(device).float()[None], g.to(device)[None])
        bank = ServiceBank(base)
        props = []
        for field in range(2):
            target = gold[2 * day + field]
            start = len(labels) + len(props)
            p = (
                propose(parent, bank, day, field, body, offsets)
                if base.use_ranges
                else []
            )
            hard = None
            if not base.use_ranges:

                def one(n, i):
                    return torch.eye(n, device=device)[i].view(1, 1, n)

                hard = parent.extract(base, one(5, day), one(3, field), body, offsets)
            queries.append(
                (
                    start,
                    start + len(p),
                    target is not None,
                    (hard == target) if not p else None,
                    family,
                )
            )
            props.extend(p)
        if props:
            encoded = nli.encode(body, props, device)
            if encoded is None:
                raise ValueError("Synthetic READ exceeds paired model limit")
            for mode, v in [
                ("context", torch.stack([q.context for q in props])),
                ("nli", encoded[0]),
            ]:
                vectors[mode].append(inputs(v, props).cpu().half())
            labels.extend(q.span == gold[2 * q.day + q.field] for q in props)
    return {
        **{m: torch.cat(v) for m, v in vectors.items()},
        "labels": torch.tensor(labels),
        "queries": queries,
        "bodies": sorted(docs),
    }


def metrics(scores, bank, threshold):
    supported = rejected = right = silent = 0
    y = bank["labels"]
    for a, b, has, fallback_correct, _ in bank["queries"]:
        if a == b:
            good = fallback_correct
        else:
            val, pos = scores[a:b].max(0)
            good = bool(y[a + int(pos)]) if float(val) >= threshold else not has
        supported += has
        rejected += not has
        right += has and good
        silent += not has and good
    return {
        "supported": supported,
        "correct_span": right,
        "unsupported": rejected,
        "abstained": silent,
    }


def fit(run, mode, seed, bank, provenance, device):
    out = run / f"{mode}-{seed}"
    out.mkdir(exist_ok=True)
    torch.manual_seed(seed)
    head = SupportHead().to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=0.0003)
    cfg = {"sources": provenance, "seed": seed, "steps": STEPS, "mode": mode}
    checkpoint = out / "last.pt"
    start = restore_checkpoint(checkpoint, head, opt, cfg) if checkpoint.exists() else 0
    x = bank["train"][mode].to(device)
    y = bank["train"]["labels"].to(device).float()
    for step in range(start + 1, STEPS + 1):
        ids = torch.randint(
            len(y), (64,), generator=torch.Generator().manual_seed(seed * 100000 + step)
        ).to(device)
        loss = F.binary_cross_entropy_with_logits(
            head(x[ids].float()).flatten(), y[ids]
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1, error_if_nonfinite=True)
        opt.param_groups[0]["lr"] = 0.00003 + 0.00027 * (1 - step / STEPS)
        opt.step()
        if step % 500 == 0:
            save_checkpoint(checkpoint, head, opt, step, cfg)
    head.eval()
    with torch.inference_mode():
        scores = {
            s: head(bank[s][mode].to(device).float()).flatten().cpu()
            for s in ("calibration", "test")
        }

    def quality(t):
        s = metrics(scores["calibration"], bank["calibration"], t)
        return s["correct_span"] / s["supported"] + s["abstained"] / s[
            "unsupported"
        ], -abs(t)

    threshold = max(range(-4, 5), key=quality)
    path = bundle(run, mode, f"{mode}-{seed}", threshold, head)
    return {s: metrics(v, bank[s], threshold) for s, v in scores.items()} | {
        "threshold": threshold,
        "reader": file_hash(path),
        "parameters_fit": sum(p.numel() for p in head.parameters()),
    }


def bundle(run, mode, name, threshold, head=None):
    base = load(RANGE)
    p = run / name / "reader.pt"
    p.parent.mkdir(exist_ok=True)
    data = (
        base
        if mode == "pointer"
        else {
            "service_parent": base,
            "service_mode": mode,
            "support_threshold": threshold,
            "inputs": base["inputs"],
            "encoder": base["encoder"],
            "normalize_clock_spans": True,
            "weights": head.cpu().state_dict() if head is not None else {},
        }
    )
    atomic_save(data, p)
    return p


def main(run, device):
    sign = signature()
    if sign[str(RANGE)] != RANGE_SHA or sign[str(FRESH)] != FRESH_SHA:
        raise ValueError("Reserved sources or starting reader changed")
    path = run / "features.pt"
    if not path.exists():
        parent = SpanPolicy.from_bundle(load(RANGE)).to(device).eval()
        worker = TextWorker("modern", device, directory=BASE / "modernbert")
        nli = Entailment().to(device)
        banks = {
            s: collect(s, worker, parent, nli, device)
            for s in ("train", "calibration", "test")
        }
        from .listener_review import read

        external = {
            hashlib.sha256(d["body"].encode()).hexdigest()
            for d in read(FRESH)["sources"]
        }
        seen = set(external)
        for bank in banks.values():
            if seen.intersection(bank["bodies"]):
                raise ValueError("Evaluation body reused across partitions")
            seen.update(bank["bodies"])
        atomic_save({"sources": sign, "banks": banks}, path)
        del nli, worker, parent, banks
    data = load(path)
    if data["sources"] != sign:
        raise ValueError("Stale training features")
    bank = data["banks"]
    result = {
        "sources": sign,
        "bank_sha256": file_hash(path),
        "documents": {s: len(b["bodies"]) for s, b in bank.items()},
        "proposals": {s: len(b["labels"]) for s, b in bank.items()},
        "steps": STEPS,
        "arms": {},
    }
    for mode in ("pointer", "zero"):
        bundle(run, mode, mode, 0)
    for seed in (37, 83):
        for mode in ("context", "nli"):
            result["arms"][f"{mode}-{seed}"] = fit(run, mode, seed, bank, sign, device)
            write_json(ROOT / "results/service-entailment-fit.json", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    args.run.mkdir(exist_ok=True, parents=True)
    with (args.run / "study.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        main(args.run, args.device)
