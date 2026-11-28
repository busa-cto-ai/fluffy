"""Fit the evidence reader's null decision where it can change the actual answer."""

import argparse
import fcntl
import random
from pathlib import Path

import torch
from torch.nn import functional as F

from src.admission import file_hash
from src.checkpoint import restore_checkpoint, save_checkpoint

from .corpus import ROOT, write_json
from .listener_review import read
from .reasoning_review import microphone
from .refine_voice import atomic_save
from .support_audio import completed
from .support_fit import ARMS, DESIGN, Data
from .support_ranker import SupportRanker
from .voice_text import UNKNOWN, reply

PROTOCOL = ROOT / "data/response-support.json"
RESULT = ROOT / "results/response-support-development.json"


def decision_masks(rows):
    supported = []
    actionable = []
    for row in rows:
        arms = [row["arms"][key] for key in ARMS]
        supported.append([a["exact"] for a in arms])
        actionable.append(
            [reply(row["field"], a["chosen_text"]) != UNKNOWN for a in arms]
        )
    correct = torch.tensor(supported)
    valid = torch.tensor(actionable)
    if (correct & ~valid).any() or correct[:, 1].any():
        raise ValueError("Invalid gold response in feature bank")
    return correct, valid


def response_scores(margin, correct, valid):
    speak = margin > 0
    supported = speak & correct
    absent = ~(speak[:, 1] & valid[:, 1])
    return {
        "handbooks": len(speak),
        "intact_exact": int(supported[:, 0].sum()),
        "other_deleted_exact": int(supported[:, 2].sum()),
        "supported_exact": int(supported.sum()),
        "missing_abstentions": int(absent.sum()),
        "missing_nulls": int((~speak[:, 1]).sum()),
        "complete_triplets": int((supported[:, 0] & supported[:, 2] & absent).sum()),
    }


def masked_mean(values, allowed):
    return (values * allowed).sum() / allowed.sum().clamp_min(1)


def loss(logits, delta, correct, valid):
    negative = valid[:, 1]
    positive = correct[:, [0, 2]]
    on = logits[:, [0, 2]]
    off = logits[:, 1:2]
    binary = 0.5 * (
        masked_mean(F.softplus(-on), positive)
        + masked_mean(F.softplus(off[:, 0]), negative)
    )
    ranking = masked_mean(F.softplus(1 + off - on), positive & negative[:, None])
    return binary + 0.3 * ranking + 0.001 * delta.square().mean()


@torch.no_grad()
def evaluate(data, model, masks):
    logits, _ = data.logits(model, torch.arange(len(data.rows)))
    return response_scores(logits, *masks)


def fit(run):
    spec = read(PROTOCOL)
    original = read(DESIGN)
    cfg = original["fit_support"]
    source = Path(spec["features"])
    parent = Path(original["reader"])
    old = read(ROOT / "results/support-deletion-fit.json")
    if old["training"]["reader"] != file_hash(parent):
        raise ValueError("Wrong comparison reader")
    bundle = torch.load(parent, map_location="cpu", weights_only=True)
    torch.manual_seed(cfg["seed"])
    model = SupportRanker(bundle["inputs"])
    missing, extra = model.load_state_dict(bundle["weights"], strict=False)
    params = {k: v for k, v in model.named_parameters() if v.requires_grad}
    if (
        set(missing) != set(params)
        or extra
        or any(not k.startswith("support.") for k in params)
    ):
        raise ValueError("Only the support head may change")
    opt = torch.optim.AdamW(params.values(), lr=0.00025)
    train = Data(source, "fit", parent)
    cal = Data(source, "calibration", parent)
    masks = decision_masks(train.rows)
    cal_masks = decision_masks(cal.rows)
    training = run / "training"
    training.mkdir(exist_ok=True, parents=True)
    state = training / "last.pt"
    provenance = {
        "design": file_hash(PROTOCOL),
        "base_design": file_hash(DESIGN),
        "features": {
            p: file_hash(source / (p + ".pt")) for p in ("fit", "calibration")
        },
        "reader": file_hash(parent),
        "trainer": file_hash(Path(__file__)),
        "support_head": file_hash(ROOT / "code/support_ranker.py"),
        "reply": file_hash(ROOT / "code/voice_text.py"),
    }
    start = restore_checkpoint(state, model, opt, provenance) if state.exists() else 0
    curve = training / "curve.json"
    history = (
        [r for r in read(curve) if r["step"] <= start]
        if start
        else [{"step": 0, **evaluate(cal, model, cal_masks)}]
    )
    for step in range(start + 1, cfg["steps"] + 1):
        idx = random.Random(cfg["seed"] + step).sample(
            range(len(train.rows)), cfg["batch_triplets"]
        )
        logits, delta = train.logits(model, idx)
        objective = loss(logits, delta, *(m[idx] for m in masks))
        opt.zero_grad(set_to_none=True)
        objective.backward()
        torch.nn.utils.clip_grad_norm_(params.values(), 1, error_if_nonfinite=True)
        opt.step()
        if step % cfg["interval"] == 0:
            history.append({"step": step, **evaluate(cal, model, cal_masks)})
            atomic_save(
                {
                    **bundle,
                    "weights": model.state_dict(),
                    "support_ranker": True,
                    "support_step": step,
                },
                training / f"reader-{step:06d}.pt",
            )
            write_json(curve.with_suffix(".tmp"), history)
            curve.with_suffix(".tmp").replace(curve)
            save_checkpoint(state, model, opt, step, provenance)

    def rank(r):
        return (
            r["supported_exact"] >= history[0]["supported_exact"]
            and r["missing_abstentions"] >= history[0]["missing_abstentions"],
            r["complete_triplets"],
            r["supported_exact"],
            r["missing_abstentions"],
            -r["step"],
        )

    chosen = max(history[1:], key=rank)
    path = training / f"reader-{chosen['step']:06d}.pt"
    fresh = Data(source, "fresh", parent)
    fresh_masks = decision_masks(fresh.rows)
    assessment = {"native": response_scores(fresh.margin, *fresh_masks)}
    for name, w in (
        ("prior_support", Path(old["reader_path"])),
        ("response_support", path),
    ):
        saved = torch.load(w, map_location="cpu", weights_only=True)
        if any(
            not torch.equal(v, saved["weights"][k])
            for k, v in bundle["weights"].items()
        ):
            raise ValueError("Frozen reader changed")
        if name == "prior_support" and file_hash(w) != old["reader_sha256"]:
            raise ValueError("Prior support comparator changed")
        model.load_state_dict(saved["weights"])
        assessment[name] = {
            "response": evaluate(fresh, model, fresh_masks),
            "span": fresh.scores(model),
        }
    write_json(
        RESULT,
        {
            "scope": "Known weekday and field on previously reviewed development cases. Response scoring uses an exact supported span and the same value validator as live inference on deletions.",
            "training": provenance,
            "train_triplets": len(train.rows),
            "deletions_with_renderable_proposal": int(masks[1][:, 1].sum()),
            "calibration": history,
            "accepted_step": max(history, key=rank)["step"],
            "evaluated_step": chosen["step"],
            "reader_path": str(path),
            "reader_sha256": file_hash(path),
            "fresh": assessment,
            "fresh_bank": file_hash(source / "fresh.pt"),
        },
    )


def replay(run, device):
    result = read(RESULT)
    reader = Path(result["reader_path"])
    source = Path(read(PROTOCOL)["features"])
    prior = Path(read(DESIGN)["reader"])
    if file_hash(reader) != result["reader_sha256"] or reader.parents[1] != run:
        raise ValueError("Selected reader differs from this training run")
    scores = {}
    with (run / "replay.log").open("a") as log:
        for panel, previous in (
            ("support-deletion", source / "baseline/support-deletion"),
            ("interleaved-rules", prior.parent / "interleaved-rules"),
        ):
            scores[panel] = microphone(
                run,
                panel,
                reader,
                device,
                log,
                previous=previous,
                previous_reader=prior,
            )
    scores["complete_deletion_triplets"] = {
        "native": completed(source / "baseline/support-deletion"),
        "response_support": completed(run / "support-deletion"),
    }
    write_json(
        ROOT / "results/response-support-replay.json",
        {"reader": result["reader_sha256"], "panels": scores},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--replay", action="store_true")
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    a.run.mkdir(parents=True, exist_ok=True)
    with (a.run / "session.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if a.replay:
            replay(a.run, a.device)
        else:
            fit(a.run)
