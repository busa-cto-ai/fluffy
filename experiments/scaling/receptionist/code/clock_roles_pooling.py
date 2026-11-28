"""Probe the existing frozen status head with different subsets of the same contextual tokens."""

import argparse
import re
from collections import Counter, defaultdict
from pathlib import Path

import torch

from src.admission import file_hash

from .clock_roles_data import DESIGN, editions
from .corpus import ROOT, SERVICES, write_json
from .evidence import SpanPolicy, TextWorker
from .listener_review import read
from .reasoning_data import BASE
from .scope_reader import sentence_means
from .weekday_states import load


def boundaries(body):
    # Evaluation-only syntax of the synthetic handbooks. No status or field labels are used.
    start = 0
    for line in body.removesuffix(".").split(". "):
        if line.startswith("Every weekday, "):
            fact, notice = (
                line.removeprefix("Every weekday, ").removesuffix(")").split(" (")
            )
        elif line.startswith("For weekday visits, "):
            fact, notice = line.removeprefix("For weekday visits, ").split(" — ")
        else:
            notice, fact = line.split(": every weekday, ")
        last = list(re.finditer(r"[A-Za-z]+", notice))[-1]
        a = start + line.index(notice)
        b = start + line.index(fact)
        yield {
            "notice": (a, a + len(notice)),
            "fact": (b, b + len(fact)),
            "final_notice_word": (a + last.start(), a + last.end()),
        }
        start += len(line) + 2


def pooled(x, groups, offsets, bounds, which):
    means = []
    for i, row in enumerate(bounds):
        a, b = row[which]
        idx = [j for j, (l, r) in enumerate(offsets) if l < b and r > a]
        if not idx or not (groups[0, idx] == i).all():
            raise ValueError("Phrase tokens crossed their source sentence")
        means.append(x[0, idx].mean(0))
    return torch.stack(means)[None]


def replace_logits(scores):
    def apply(_mod, _inputs, output):
        if scores.shape != output.shape:
            raise ValueError("Unexpected sentence status shape")
        return scores

    return apply


@torch.inference_mode()
def evaluate(run, device):
    cfg = read(DESIGN)
    source = run / "decisions.json"
    written = read(ROOT / "results/clock-roles-written.json")
    reader = run / "broad-cross/reader.pt"
    if written["decisions"] != file_hash(source) or written["weights"][
        "broad-cross"
    ] != file_hash(reader):
        raise ValueError("Prior reader or scores changed")
    saved = {
        (r["book"], r["edit"], r["layout"]): r["predicted"]["broad-cross"]
        for r in read(source)
        if r["panel"] == "new-role-pairs"
    }
    model = SpanPolicy.from_bundle(load(reader)).eval()
    worker = TextWorker("modern", device, directory=BASE / "modernbert")
    d, f = torch.eye(5)[:, None, None], torch.eye(3)[:, None, None]
    report = defaultdict(Counter)
    for i in range(cfg["development_books"]):
        for row in editions("development", cfg["development_start"] + 2 * i, "fresh"):
            body = row["body"]
            x, g, off = worker.encode(
                body, SERVICES[i % 3].capitalize() + " visitor schedule"
            )
            x, g = x.float()[None], g[None]
            bounds = list(boundaries(body))
            status = torch.tensor([1 if row["active"][j] else 2 for j in row["order"]])
            for mode in ("whole", "notice", "fact", "final_notice_word"):
                means = (
                    sentence_means(x, g)[0]
                    if mode == "whole"
                    else pooled(x, g, off, bounds, mode)
                )
                logits = model.binding.status(means)
                with model.binding.status.register_forward_hook(replace_logits(logits)):
                    bank = model.publish(x, g)
                pred = [model.extract(bank, d[i % 5], v, body, off) for v in f]
                if (
                    mode == "whole"
                    and pred
                    != saved[row["book"], row["edit"], ("early", "late")[row["role"]]]
                ):
                    raise ValueError("Baseline failed to reproduce")
                report[mode].update(
                    bodies=1,
                    exact=pred == row["gold"],
                    sentences=len(status),
                    correct_status=int((logits.argmax(-1)[0] == status).sum()),
                    returned_withdrawn=sum(
                        p is not None and s is None
                        for p, s in zip(pred, row["gold"], strict=True)
                    ),
                )
    write_json(
        ROOT / "results/clock-roles-pooling.json",
        {
            "reader": file_hash(reader),
            "decisions": file_hash(source),
            "code": file_hash(Path(__file__)),
            "scores": report,
            "condition": "same frozen weights, complete contextual READ; vary token averaging only at status readout",
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    evaluate(a.run, a.device)
