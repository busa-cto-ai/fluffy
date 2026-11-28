"""Trace action and outcome supervision from contextual tokens to exact handbook spans."""

import argparse
import hashlib
from collections import Counter, defaultdict
from itertools import chain
from pathlib import Path

import numpy as np
import torch

from src.admission import file_hash

from .authority_attention_eval import new_cases
from .authority_attention_intervene import old_cases
from .clock_roles_pooling import boundaries
from .corpus import ROOT, write_json
from .decision_cases import DESIGN, written_cases
from .decision_factors_fit import (
    ARMS,
    PARENT,
    PREVIOUS,
    SEEDS,
    lookup,
    target_factors,
    training_labels,
)
from .evidence import SpanPolicy, TextWorker
from .listener_review import read
from .reasoning_data import BASE
from .weekday_states import load


def training(model, corpus, factors):
    decisions, truth = [], []
    for x, n in zip(
        corpus["x"][::3].split(128), corpus["lengths"][::3].split(128), strict=True
    ):
        mask = torch.arange(x.shape[1])[None, None] < n[:, None, None]
        features = model.binding.pool_authority(x.float(), mask)
        decisions.extend(model.binding.status(features)[..., 0, :].argmax(-1).tolist())
        truth.extend(features[:, 0, -2:].gt(0).tolist())
    correct = torch.tensor(decisions) == corpus["y"][::3]
    return {
        "editions": len(correct),
        "correct_status": int(correct.sum()),
        "complete_quartets": int(correct.view(-1, 4).all(-1).sum()),
        "component_correct": (torch.tensor(truth) == factors).sum(0).tolist(),
    }


def paired(rows, seed):
    grouped = defaultdict(list)
    for r in rows:
        lo, hi = (r["outputs"][f"{a}-{seed}"] for a in ARMS)
        grouped[r["book"]].append(
            int(hi["spans"] == r["gold"]) - int(lo["spans"] == r["gold"])
        )
    bybook = np.asarray([np.mean(edits) for edits in grouped.values()])
    rng = np.random.default_rng(883)
    sampled = bybook[rng.integers(len(bybook), size=(5000, len(bybook)))].mean(1)
    return {
        "difference_pp": float(100 * bybook.mean()),
        "book_resample_95_pp": (100 * np.quantile(sampled, [0.025, 0.975])).tolist(),
    }


@torch.inference_mode()
def evaluate(run, device):
    paths = {"parent": PARENT} | {
        f"{a}-{s}": run / f"{a}-{s}" / "reader.pt" for s in SEEDS for a in ARMS
    }
    w = {k: file_hash(p) for k, p in paths.items()}
    for arm in list(paths)[1:]:
        if w[arm] != read(ROOT / f"results/decision-factors-fit-{arm}.json")["reader"]:
            raise ValueError("Reader differs from completed fit")
    models = {k: SpanPolicy.from_bundle(load(v)).eval() for k, v in paths.items()}
    for s in SEEDS:
        g, h = (models[f"{a}-{s}"].binding.decision.gate for a in ARMS)
        if any(
            not torch.equal(p, q)
            for p, q in zip(g.parameters(), h.parameters(), strict=True)
        ):
            raise ValueError("The two matched decision gates differ")
    corpus = load(PREVIOUS / "composed.pt")
    train_hashes = set(corpus["bodies"]) | set(load(PREVIOUS / "plain.pt")["bodies"])
    prior = read(ROOT / "results/authority-attention-written.json")
    archive = PREVIOUS / "decisions.json"
    if (
        file_hash(archive) != prior["decisions"]
        or w["parent"] != prior["models"]["composed-attention"]
    ):
        raise ValueError("Historical comparison changed")
    earlier = {
        (r["panel"], r["book"], r["edit"], r["layout"]): r for r in read(archive)
    }
    targets = training_labels(corpus)
    training_fit = {
        k: training(m, corpus, targets) for k, m in models.items() if k != "parent"
    }
    worker = TextWorker("modern", device, directory=BASE / "modernbert")
    reports, phrases, traces = (
        defaultdict(lambda: defaultdict(Counter)),
        defaultdict(lambda: defaultdict(Counter)),
        [],
    )
    days, fields = torch.eye(5)[:, None, None], torch.eye(3)[:, None, None]
    for r in chain(new_cases(), written_cases(), old_cases()):
        panel, body, gold = r["panel"], r["body"], r["gold"]
        digest = hashlib.sha256(body.encode()).hexdigest()
        if digest in train_hashes:
            raise ValueError("Training body in written evaluation")
        x, g, off = worker.encode(body, r["title"])
        x, g = x.float()[None], g[None]
        members = g[:, None] == torch.arange(len(r["order"]))[None, :, None]
        answers = r.get("factors")
        if panel == "decisions":
            answers = target_factors(r, lookup("development"))
        words = (
            [body[slice(*reg["notice"])] for reg in boundaries(body)]
            if panel == "new-role-pairs"
            else []
        )
        outputs = {}
        for arm, model in models.items():
            b = model.publish(x, g)
            spans = [model.extract(b, days[r["day"]], f, body, off) for f in fields]
            if panel != "recombined" and arm == "parent":
                old = earlier[panel, r["book"], r["edit"], r["layout"]]
                if (
                    old["body_sha256"],
                    old["gold"],
                    old["predicted"]["composed-attention"],
                ) != (digest, gold, spans):
                    raise ValueError("Previous result did not reproduce")
            count = reports[arm][panel]
            count.update(
                editions=1,
                exact=spans == gold,
                current=sum(v is not None for v in gold),
                current_exact=sum(
                    p == v and v is not None for p, v in zip(spans, gold, strict=True)
                ),
                withdrawn=sum(v is None for v in gold),
                withdrawn_returned=sum(
                    p is not None and v is None
                    for p, v in zip(spans, gold, strict=True)
                ),
            )
            outputs[arm] = {"spans": spans}
            features = model.binding.pool_authority(x, members)
            roles = model.binding.status(features)[0].argmax(-1)
            for j, word in enumerate(words):
                if word.startswith("Cancellation of this listing was"):
                    phrases[arm][word].update(
                        n=1, current=int(roles[j]) == 1, withdrawn=int(roles[j]) == 2
                    )
            if answers is not None:
                f = r["target"]
                j = r["order"].index(f)
                count.update(
                    target_exact=spans[f] == gold[f],
                    target_status=int(roles[j]) == (1 if r["current"][f] else 2),
                )
                if arm != "parent":
                    ag, vg = answers
                    gate, action, verdict = (features[0, j, -3:] >= 0).tolist()
                    outputs[arm]["components"] = [gate, action, verdict]
                    count.update(
                        gate=gate,
                        action=action == ag,
                        outcome=verdict == vg,
                        both_components=(action, verdict) == (bool(ag), bool(vg)),
                        status_if_routed=(action == verdict) == (ag == vg),
                    )
        traces.append(
            {
                "panel": panel,
                "book": r["book"],
                "body": digest,
                "gold": gold,
                "target": r.get("target"),
                "factors": answers,
                "outputs": outputs,
            }
        )
    effects = {}
    for panel in dict.fromkeys(r["panel"] for r in traces):
        rows = [r for r in traces if r["panel"] == panel]
        groups = defaultdict(list)
        for r in rows:
            groups[r["book"]].append(r)
        for arm in paths:
            c = reports[arm][panel]
            c.update(
                books=len(groups),
                complete_books=sum(
                    all(r["outputs"][arm]["spans"] == r["gold"] for r in book)
                    for book in groups.values()
                ),
            )
            if rows[0]["target"] is not None:
                c.update(
                    complete_target_books=sum(
                        all(
                            r["outputs"][arm]["spans"][r["target"]]
                            == r["gold"][r["target"]]
                            for r in book
                        )
                        for book in groups.values()
                    )
                )
        effects[panel] = {str(s): paired(rows, s) for s in SEEDS}
    out = run / "written.json"
    write_json(out, traces)
    write_json(
        ROOT / "results/decision-factors-written.json",
        {
            "code": file_hash(Path(__file__)),
            "design": file_hash(DESIGN),
            "decisions": file_hash(out),
            "models": w,
            "training_fit": training_fit,
            "scores": reports,
            "paired": effects,
            "old_wording": phrases,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    evaluate(args.run, args.device)
