"""Fit a publication-time status adapter and verify it on unseen phrasing and audio."""

import argparse
import fcntl
import math
import random
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from src.admission import file_hash
from src.checkpoint import restore_checkpoint, save_checkpoint

from .corpus import ROOT, write_json
from .evidence import SpanPolicy, collate
from .listener_review import read
from .reader_rehearsal import REHEARSAL
from .reasoning_fit import rate, score
from .reasoning_review import fresh, microphone, revision_pairs
from .rule_reader import AlignedRuleReader
from .status_alignment_data import DESIGN, cache


def paired_teacher(rows, sentence_count, device):
    return torch.stack(
        [
            F.pad(r["teacher"], (0, sentence_count - r["teacher"].size(-1)), value=-1e4)
            for r in rows
        ]
    ).to(device)


def train(run, parent, rehearsal, device):
    cfg = read(DESIGN)
    torch.manual_seed(cfg["seed"])
    parent_bundle = torch.load(parent, weights_only=True, map_location="cpu")
    model = AlignedRuleReader(parent_bundle["inputs"]).to(device)
    missing, extra = model.load_state_dict(parent_bundle["weights"], strict=False)
    trainable = {k: v for k, v in model.named_parameters() if v.requires_grad}
    if set(missing) != set(trainable) or extra:
        raise ValueError("Only new alignment weights may be trained")
    teacher = SpanPolicy.from_bundle(parent_bundle).to(device).eval()
    optimizer = torch.optim.AdamW(trainable.values(), lr=3e-4)
    hashes = {}
    data = {}
    for part in ("fit", "calibration"):
        for label, path, design in (
            ("revision", run / (part + ".pt"), DESIGN),
            ("retention", rehearsal / "rehearsal-banks" / (part + ".pt"), REHEARSAL),
        ):
            datafile = torch.load(path, weights_only=True, map_location="cpu")
            if (datafile["provenance"]["part"], datafile["provenance"]["design"]) != (
                part,
                file_hash(design),
            ):
                raise ValueError("Unexpected training or calibration roster")
            hashes[part + "_" + label] = file_hash(path)
            for family in (
                ("revision",) if label == "revision" else ("ordinary", "archive")
            ):
                data[part, family] = [
                    r for r in datafile["rows"] if r["family"] == family
                ]
    revisions = data["fit", "revision"]
    pairs = list(zip(revisions[::2], revisions[1::2], strict=True))
    if any(
        a["episode"] != b["episode"] or (a["revision"], b["revision"]) != (0, 1)
        for a, b in pairs
    ):
        raise ValueError("Incomplete polarity-swap pair")
    prov = {
        "parent_sha256": file_hash(parent),
        "design": file_hash(DESIGN),
        "banks": hashes,
        "trainable": sum(p.numel() for p in trainable.values()),
        "seed": cfg["seed"],
        "trainer": file_hash(Path(__file__)),
        "reader": file_hash(ROOT / "code/rule_reader.py"),
    }
    if prov["parent_sha256"] != cfg["parent_sha256"]:
        raise ValueError("Unexpected starting reader")
    folder = run / "training"
    folder.mkdir(exist_ok=True)
    last, metrics = folder / "last.pt", folder / "calibration.json"
    step0 = restore_checkpoint(last, model, optimizer, prov) if last.is_file() else 0

    def assess(step):
        return {
            "step": step,
            **{
                k: score(model, data["calibration", k], device)
                for k in ("revision", "ordinary", "archive")
            },
        }

    hist = (
        [r for r in read(metrics)["history"] if r["step"] <= step0]
        if step0
        else [assess(0)]
    )
    for step in range(step0 + 1, cfg["steps"] + 1):
        rng = random.Random(cfg["seed"] + step)
        paired = [row for pair in rng.sample(pairs, 4) for row in pair]
        controls = rng.sample(data["fit", "ordinary"], 2) + rng.sample(
            data["fit", "archive"], 2
        )
        rows = paired + controls
        x, g, y, days, fields = collate(rows, device)
        model.train()
        bank = model.publish(x, g)
        sent = model(bank, days, fields)[0]
        target = y[:, :, 0] + 1
        with torch.no_grad():
            n = len(paired)
            control = teacher(teacher.publish(x[n:], g[n:]), days[n:], fields[n:])[0]
            reference = torch.cat(
                [
                    paired_teacher(paired, sent.size(-1), device),
                    F.pad(control, (0, sent.size(-1) - control.size(-1)), value=-1e4),
                ]
            )
            reliable = reference.argmax(-1) == target
        status = pad_sequence([r["stale"] for r in rows], batch_first=True).to(device)
        valid = bank[3]
        ce = F.cross_entropy(sent.flatten(0, 1), target.flatten(), reduction="none")
        importance = 1 + 2 * (target.flatten() == 0)
        distill = F.kl_div(
            (sent / 2).log_softmax(-1), (reference / 2).softmax(-1), reduction="none"
        ).sum(-1)
        loss = (
            (ce * importance).sum() / importance.sum()
            + F.binary_cross_entropy_with_logits(
                bank[0][:, 1:, -1][valid], status[valid].float()
            )
            + 4 * (distill * reliable).sum() / reliable.sum().clamp_min(1)
        )
        optimizer.param_groups[0]["lr"] = (
            0.00003 + 0.00027 * (1 + math.cos(math.pi * step / cfg["steps"])) / 2
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable.values(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        if step % cfg["interval"] == 0:
            hist.append(assess(step))
            dest = folder / f"reader-{step:06d}.pt"
            tmp = dest.with_suffix(".tmp")
            torch.save(
                {
                    **parent_bundle,
                    "aligned_rule_keys": True,
                    "alignment_step": step,
                    "weights": model.state_dict(),
                },
                tmp,
            )
            tmp.replace(dest)
            tmp = metrics.with_suffix(".tmp")
            write_json(tmp, {"provenance": prov, "history": hist})
            tmp.replace(metrics)
            save_checkpoint(last, model, optimizer, step, prov)

    def rank(r):
        drop = max(
            max(
                0,
                (hist[0][k]["supported_exact"] - r[k]["supported_exact"])
                / r[k]["supported"],
            )
            for k in ("ordinary", "archive")
        )
        s = r["revision"]
        return (-drop, rate(s), s["supported_exact"] + s["missing_null"], -r["step"])

    selected = max(hist, key=rank)
    path = folder / f"reader-{selected['step']:06d}.pt" if selected["step"] else parent
    write_json(
        folder / "selection.json",
        {
            "path": str(path),
            "sha256": file_hash(path),
            "selected": selected,
            "parent": hist[0],
        },
    )


def review(run, parent, rehearsal, device):
    selection = read(run / "training/selection.json")
    reader = Path(selection["path"])
    if (
        file_hash(reader) != selection["sha256"]
        or file_hash(parent) != read(DESIGN)["parent_sha256"]
    ):
        raise ValueError("Unexpected reader for evaluation")
    weights = {"rehearsal": parent, "aligned": reader}
    rosters = torch.load(
        run / "confirmation.pt", map_location="cpu", weights_only=True
    )["rows"]
    group = {r["episode"]: r["marker_group"] for r in rosters}
    trace = run / "confirmation-decisions.json"
    heldout = fresh(trace, run / "confirmation.pt", DESIGN, weights, device)
    decisions = read(trace)
    families = [
        {
            "markers": pair,
            "paired": {
                arm: revision_pairs([r for r in rows if group[r["episode"]] == i])
                for arm, rows in decisions.items()
            },
        }
        for i, pair in enumerate(read(DESIGN)["confirmation"]["markers"])
    ]
    prev = read(ROOT / "results/reader-rehearsal-development.json")
    with (run / "audio.log").open("a") as log:
        audio = {
            panel: microphone(run, panel, reader, device, log)
            for panel in ("answerability", "weekdays")
        }
    for p, result in audio.items():
        source = rehearsal / p / "traces.jsonl"
        if file_hash(source) != prev["microphone"][p]["trace_sha256"]:
            raise ValueError("Changed rehearsal audio comparator")
        result["rehearsal_scores"] = prev["microphone"][p]["challenger"]
    old, new = (
        torch.load(p, weights_only=True, map_location="cpu")["weights"]
        for p in (parent, reader)
    )
    if any(not torch.equal(t, new[k]) for k, t in old.items()):
        raise ValueError("A pretrained reader parameter changed")
    training = read(run / "training/calibration.json")
    write_json(
        ROOT / "results/status-alignment-development.json",
        {
            "scope": "Development only. The novel wording panel supplies the intended day and field. Spoken trials reuse existing development recordings. Each model uses its own extracted spans and generated audio.",
            "design_sha256": file_hash(DESIGN),
            "training": training["provenance"],
            "completed_steps": training["history"][-1]["step"],
            "selection": selection,
            "confirmation": heldout,
            "wording_families": families,
            "microphone": audio,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument(
        "--rehearsal", type=Path, default=Path("runs/receptionist-reader-rehearsal-01")
    )
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    a.run.mkdir(parents=True, exist_ok=True)
    parent = Path(read(a.rehearsal / "training/selection.json")["path"])
    with (a.run / "study.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for part in ("fit", "calibration", "confirmation"):
            cache(a.run, part, parent, a.device)
        train(a.run, parent, a.rehearsal, a.device)
        review(a.run, parent, a.rehearsal, a.device)
