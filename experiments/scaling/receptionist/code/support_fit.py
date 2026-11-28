"""Train and evaluate a support-only correction for the frozen ranked evidence reader."""

import argparse
import fcntl
import random
from pathlib import Path

import torch
from torch.nn import functional as F

from src.admission import file_hash
from src.checkpoint import restore_checkpoint, save_checkpoint

from .corpus import FIELDS, ROOT, write_json
from .listener_review import read
from .reasoning_review import microphone
from .refine_voice import atomic_save
from .support_deletion import DESIGN, score
from .support_ranker import SupportRanker

ARMS = ("intact", "requested_deleted", "other_deleted")
RESULT = ROOT / "results/support-deletion-fit.json"


class Data:
    def __init__(self, run, part, reader):
        trace = run / (part + ".json")
        rows = read(trace)
        data = torch.load(run / (part + ".pt"), map_location="cpu", weights_only=True)
        if (data["reader"], data["recipe"], data["trace"], data["generator"]) != (
            file_hash(reader),
            file_hash(DESIGN),
            file_hash(trace),
            file_hash(ROOT / "code/support_deletion.py"),
        ):
            raise ValueError("Unexpected support features or interventions")
        self.rows = rows
        self.context = data["context"]
        self.margin = torch.tensor(
            [[r["arms"][k]["margin"] for k in ARMS] for r in rows]
        )
        self.slot = torch.tensor([r["day"] * len(FIELDS) + r["field"] for r in rows])
        if self.context.shape[:2] != self.margin.shape:
            raise ValueError("Missing intervention features")

    def logits(self, model, idx):
        correction = (
            model.support(self.context[idx])
            .gather(-1, self.slot[idx, None, None].expand(-1, 3, 1))
            .squeeze(-1)
        )
        return self.margin[idx] + correction, correction

    @torch.no_grad()
    def scores(self, model):
        pred, _ = self.logits(model, torch.arange(len(self.rows)))
        rows = [
            {
                "arms": {
                    key: {**row["arms"][key], "margin": float(v)}
                    for key, v in zip(ARMS, vals, strict=True)
                }
            }
            for row, vals in zip(self.rows, pred, strict=True)
        ]
        return score(rows, 0)


def fit(run):
    recipe = read(DESIGN)
    cfg = recipe["fit_support"]
    prior = Path(recipe["reader"])
    bundle = torch.load(prior, map_location="cpu", weights_only=True)
    torch.manual_seed(cfg["seed"])
    model = SupportRanker(bundle["inputs"])
    missing, extra = model.load_state_dict(bundle["weights"], strict=False)
    params = {k: v for k, v in model.named_parameters() if v.requires_grad}
    if (
        set(missing) != set(params)
        or extra
        or not all(k.startswith("support.") for k in params)
    ):
        raise ValueError("Only support-head parameters may train")
    train = Data(run, "fit", prior)
    cal = Data(run, "calibration", prior)
    opt = torch.optim.AdamW(params.values(), lr=0.00025)
    prov = {
        "design": file_hash(DESIGN),
        "reader": file_hash(prior),
        "fit_bank": file_hash(run / "fit.pt"),
        "calibration_bank": file_hash(run / "calibration.pt"),
        "trainer": file_hash(Path(__file__)),
        "support_head": file_hash(ROOT / "code/support_ranker.py"),
        "trainable_parameters": sum(t.numel() for t in params.values()),
    }
    folder = run / "training"
    folder.mkdir(exist_ok=True)
    last = folder / "last.pt"
    step0 = restore_checkpoint(last, model, opt, prov) if last.exists() else 0
    path = folder / "curve.json"
    history = (
        [r for r in read(path) if r["step"] <= step0]
        if step0
        else [{"step": 0, **cal.scores(model)}]
    )
    truth = torch.tensor([1.0, 0.0, 1.0])
    for step in range(step0 + 1, cfg["steps"] + 1):
        idx = random.Random(cfg["seed"] + step).sample(
            range(len(train.rows)), cfg["batch_triplets"]
        )
        logits, delta = train.logits(model, idx)
        binary = F.binary_cross_entropy_with_logits(logits, truth.expand_as(logits))
        ranking = F.softplus(1 + logits[:, 1:2] - logits[:, [0, 2]]).mean()
        loss = binary + 0.3 * ranking + 0.001 * delta.square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params.values(), 1, error_if_nonfinite=True)
        opt.step()
        if step % cfg["interval"] == 0:
            history.append({"step": step, **cal.scores(model)})
            atomic_save(
                {
                    **bundle,
                    "weights": model.state_dict(),
                    "support_ranker": True,
                    "support_step": step,
                },
                folder / f"reader-{step:06d}.pt",
            )
            tmp = folder / "curve.tmp"
            write_json(tmp, history)
            tmp.replace(path)
            save_checkpoint(last, model, opt, step, prov)

    def rank(row):
        return (
            row["missing_abstained"] >= history[0]["missing_abstained"],
            row["complete_triplets"],
            row["missing_abstained"],
            -row["step"],
        )

    accepted = max(history, key=rank)
    trial = max(history[1:], key=rank)
    weight = folder / f"reader-{trial['step']:06d}.pt"
    state = torch.load(weight, map_location="cpu", weights_only=True)
    model.load_state_dict(state["weights"])
    if any(
        not torch.equal(state["weights"][k], v) for k, v in bundle["weights"].items()
    ):
        raise ValueError("A written ranking or extraction weight changed")
    fresh = Data(run, "fresh", prior)
    control = read(ROOT / "results/support-deletion-control.json")
    if control["traces"]["fresh"] != file_hash(run / "fresh.json") or control["fresh"][
        "native"
    ] != score(fresh.rows, 0):
        raise ValueError("Fresh handbook controls changed")
    write_json(
        RESULT,
        {
            "scope": "Frozen fact-ranking reader and text encoder, known day and field. New support head updates only the null score. Calibration selects among ten trained snapshots; the native reader also remains eligible.",
            "training": prov,
            "steps": cfg["steps"],
            "calibration": history,
            "accepted_step": accepted["step"],
            "evaluated_step": trial["step"],
            "reader_path": str(weight),
            "reader_sha256": file_hash(weight),
            "fresh_bank": file_hash(run / "fresh.pt"),
            "fresh": {
                "native": control["fresh"]["native"],
                "threshold": control["fresh"]["fitted"],
                "learned": fresh.scores(model),
            },
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--replay", action="store_true")
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    with (a.run / "fit.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if a.replay:
            report = read(RESULT)
            w = Path(report["reader_path"])
            if file_hash(w) != report["reader_sha256"]:
                raise ValueError("Selected checkpoint changed")
            parent = Path(read(DESIGN)["reader"])
            with (a.run / "replay.log").open("a") as log:
                r = microphone(
                    a.run,
                    "interleaved-rules",
                    w,
                    a.device,
                    log,
                    previous=parent.parent / "interleaved-rules",
                    previous_reader=parent,
                )
            write_json(
                ROOT / "results/support-deletion-replay.json",
                {
                    "reader_sha256": file_hash(w),
                    "trace_sha256": file_hash(a.run / "interleaved-rules/traces.jsonl"),
                    "microphone": r,
                },
            )
        else:
            fit(a.run)
