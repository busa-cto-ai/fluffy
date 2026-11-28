"""Flatten a trained token query on the same READ while retaining its learned status classifier."""

import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
from itertools import chain
from pathlib import Path

import torch

from src.admission import file_hash

from .authority_attention_data import START
from .authority_attention_eval import new_cases
from .clock_roles_data import DESIGN as CLOCK_DESIGN
from .clock_roles_data import editions
from .clock_roles_pooling import boundaries
from .corpus import ROOT, SERVICES, write_json
from .evidence import SpanPolicy, TextWorker
from .listener_review import read
from .reasoning_data import BASE
from .telephone_binding_audit import clamp
from .weekday_states import load


def old_cases():
    cfg = read(CLOCK_DESIGN)
    for i in range(cfg["development_books"]):
        for row in editions("development", cfg["development_start"] + 2 * i, "fresh"):
            yield row | {
                "panel": "new-role-pairs",
                "day": i % 5,
                "title": SERVICES[i % 3].capitalize() + " visitor schedule",
                "current": row["active"],
                "layout": ("early", "late")[row["role"]],
            }


@torch.inference_mode()
def intervene(run, device):
    baseline = read(ROOT / "results/authority-attention-written.json")
    decisions = run / "decisions.json"
    if file_hash(decisions) != baseline["decisions"]:
        raise ValueError("Changed fitted decisions")
    archived = {
        (r["panel"], r["book"], r["edit"], r["layout"]): r for r in read(decisions)
    }
    paths = {
        "start": START,
        "composed-mean": run / "composed-mean/reader.pt",
        "composed-attention": run / "composed-attention/reader.pt",
    }
    if any(file_hash(p) != baseline["models"][k] for k, p in paths.items()):
        raise ValueError("Different comparison weights")
    models = {k: SpanPolicy.from_bundle(load(p)).eval() for k, p in paths.items()}
    flat = SpanPolicy.from_bundle(load(paths["composed-attention"])).eval()
    flat.binding.token_query.weight.zero_()
    models["flattened"] = flat
    worker = TextWorker("modern", device, directory=BASE / "modernbert")
    counts = {a: defaultdict(Counter) for a in models}
    phrases = {a: defaultdict(Counter) for a in models}
    supplied = defaultdict(lambda: defaultdict(Counter))
    day, field = torch.eye(5)[:, None, None], torch.eye(3)[:, None, None]
    for r in chain(old_cases(), new_cases()):
        body = r["body"]
        x, g, off = worker.encode(body, r["title"])
        x, g = x.float()[None], g[None]
        members = g[:, None, :] == torch.arange(len(r["order"]))[None, :, None]
        roles = torch.tensor([1 if r["current"][f] else 2 for f in r["order"]])
        source = archived[r["panel"], r["book"], r["edit"], r["layout"]]
        words = (
            [body[slice(*b["notice"])] for b in boundaries(body)]
            if r["panel"] == "new-role-pairs"
            else []
        )
        for arm, model in models.items():
            logits = model.binding.status(model.binding.pool_authority(x, members))[0]
            p = logits.argmax(-1)
            b = model.publish(x, g)
            z = [model.extract(b, day[r["day"]], f, body, off) for f in field]
            if arm != "flattened" and source["predicted"][arm] != z:
                raise ValueError("Trained predictions differ from the written study")
            c = counts[arm][r["panel"]]
            c.update(
                editions=1,
                exact=z == r["gold"],
                sentences=len(p),
                correct=int((p == roles).sum()),
            )
            for i, w in enumerate(words):
                phrases[arm][w].update(
                    sentences=1,
                    current=int(p[i] == 1),
                    withdrawn=int(p[i] == 2),
                    other=int(p[i] == 0),
                    correct=int(p[i] == roles[i]),
                )
        if r["panel"] in ("decisions", "paragraphs"):
            model = models["composed-attention"]
            for mode in ("field", "status", "both"):
                with ExitStack() as hooks:
                    if mode in ("field", "both"):
                        hooks.enter_context(
                            model.binding.field.register_forward_hook(clamp(r["order"]))
                        )
                    if mode in ("status", "both"):
                        hooks.enter_context(
                            model.binding.status.register_forward_hook(
                                clamp(roles.tolist())
                            )
                        )
                    bank = model.publish(x, g)
                pred = [model.extract(bank, day[r["day"]], f, body, off) for f in field]
                supplied[r["panel"]][mode].update(
                    editions=1,
                    exact=pred == r["gold"],
                    target_exact=pred[r["target"]] == r["gold"][r["target"]],
                )
    write_json(
        ROOT / "results/authority-attention-intervention.json",
        {
            "code": file_hash(Path(__file__)),
            "decisions": file_hash(decisions),
            "scores": counts,
            "earlier_notice_phrases": phrases,
            "supplied_labels_composed_attention": supplied,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    intervene(a.run, a.device)
