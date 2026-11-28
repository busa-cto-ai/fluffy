"""Replace one learned notice decision at a time on the same published handbook."""

import argparse
import hashlib
from collections import Counter, defaultdict
from contextlib import ExitStack
from itertools import chain
from pathlib import Path

import torch

from src.admission import file_hash

from .authority_attention_eval import new_cases
from .clock_roles_pooling import boundaries
from .corpus import ROOT, write_json
from .decision_cases import written_cases
from .decision_factors_fit import SEEDS, lookup
from .evidence import SpanPolicy, TextWorker
from .listener_review import read
from .reasoning_data import BASE
from .telephone_binding_audit import clamp
from .weekday_states import load


def annotation(row):
    stated, factors = [], []
    table = lookup("development")
    for j, (region, f) in enumerate(
        zip(boundaries(row["body"]), row["order"], strict=True)
    ):
        words = row["body"][slice(*region["notice"])]
        if row["panel"] == "decisions":
            pair = table[words]
        elif f == row["target"]:
            pair = row["factors"]
        else:
            pair = None
        stated.append(pair is not None)
        if pair is not None and (pair[0] == pair[1]) != row["current"][f]:
            raise ValueError(f"Sentence {j} has inconsistent status")
        factors.append(pair or (0, 0))
    return torch.tensor(stated)[None, :, None], torch.tensor(factors)[None]


def override(kind, explicit, actual):
    def apply(_mod, _args, result):
        gate, bits = result
        if kind in ("gate", "all-components"):
            gate = torch.where(explicit, 1.0, -1.0).to(gate)
        if kind in ("action", "outcome", "both-components", "all-components"):
            replace = torch.tensor([kind != "outcome", kind != "action"])
            bits = torch.where(explicit & replace, (2 * actual - 1).to(bits) * 20, bits)
        return gate, bits

    return apply


@torch.inference_mode()
def audit(run, device):
    previous = read(ROOT / "results/decision-factors-written.json")
    source = run / "written.json"
    if file_hash(source) != previous["decisions"]:
        raise ValueError("Different learned predictions")
    archived = {(r["panel"], r["book"], r["body"]): r for r in read(source)}
    models = {}
    for seed in SEEDS:
        k = f"factors-{seed}"
        p = run / k / "reader.pt"
        if file_hash(p) != previous["models"][k]:
            raise ValueError("Different fitted weights")
        models[k] = SpanPolicy.from_bundle(load(p)).eval()
    worker = TextWorker("modern", device, directory=BASE / "modernbert")
    days, fields = torch.eye(5)[:, None, None], torch.eye(3)[:, None, None]
    tally = defaultdict(lambda: defaultdict(Counter))
    diagnostic = defaultdict(lambda: defaultdict(lambda: defaultdict(Counter)))
    for r in chain(
        (v for v in new_cases() if v["panel"] == "decisions"), written_cases()
    ):
        panel, body = r["panel"], r["body"]
        saved = archived[panel, r["book"], hashlib.sha256(body.encode()).hexdigest()]
        if saved["gold"] != r["gold"]:
            raise ValueError("Handbook labels differ")
        explicit, bits = annotation(r)
        x, g, off = worker.encode(body, r["title"])
        x, g = x[None].float(), g[None]
        members = g[:, None] == torch.arange(len(r["order"]))[None, :, None]
        status = [1 if r["current"][f] else 2 for f in r["order"]]
        for k, m in models.items():
            gate, _ = m.binding.decision(x, members)
            c = tally[k][panel]
            c.update(
                explicit=int(explicit.sum()),
                detected=int(((gate >= 0) & explicit).sum()),
                ordinary=int((~explicit).sum()),
                ordinary_routed=int(((gate >= 0) & ~explicit).sum()),
            )
            for kind in (
                "learned",
                "gate",
                "action",
                "outcome",
                "both-components",
                "all-components",
                "status",
                "status-and-field",
            ):
                with ExitStack() as stack:
                    if kind.startswith("status"):
                        stack.enter_context(
                            m.binding.status.register_forward_hook(clamp(status))
                        )
                        if kind == "status-and-field":
                            stack.enter_context(
                                m.binding.field.register_forward_hook(clamp(r["order"]))
                            )
                    elif kind != "learned":
                        stack.enter_context(
                            m.binding.decision.register_forward_hook(
                                override(kind, explicit, bits)
                            )
                        )
                    bank = m.publish(x, g)
                pred = [m.extract(bank, days[r["day"]], f, body, off) for f in fields]
                if kind == "learned" and saved["outputs"][k]["spans"] != pred:
                    raise ValueError(
                        "Learned full-passage predictions did not reproduce"
                    )
                diagnostic[k][panel][kind].update(
                    editions=1,
                    exact=pred == r["gold"],
                    target_exact=pred[r["target"]] == r["gold"][r["target"]],
                )
    write_json(
        ROOT / "results/decision-factors-interventions.json",
        {
            "source": file_hash(source),
            "code": file_hash(Path(__file__)),
            "gate": tally,
            "scores": diagnostic,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    audit(args.run, args.device)
