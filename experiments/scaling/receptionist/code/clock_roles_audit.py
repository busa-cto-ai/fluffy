"""Replace field identity and authority predictions independently on unseen role pairs."""

import argparse
import hashlib
from collections import Counter, defaultdict
from contextlib import ExitStack
from pathlib import Path

import torch

from src.admission import file_hash

from .clock_roles_data import DESIGN, editions, inventory_for
from .corpus import ROOT, SERVICES, write_json
from .evidence import SpanPolicy, TextWorker, label_bank
from .listener_review import read
from .reasoning_data import BASE
from .scope_reader import sentence_means
from .telephone_binding_audit import clamp
from .weekday_states import load


@torch.inference_mode()
def audit(run, device):
    recorded = read(ROOT / "results/clock-roles-written.json")
    results = run / "decisions.json"
    if file_hash(results) != recorded["decisions"]:
        raise ValueError("Different source decisions")
    saved = {
        (r["book"], r["edit"], r["layout"]): r
        for r in read(results)
        if r["panel"] == "new-role-pairs"
    }
    regs = read(DESIGN)
    paths = {arm: run / arm / "reader.pt" for arm in ("narrow-repeat", "broad-cross")}
    if any(file_hash(p) != recorded["weights"][a] for a, p in paths.items()):
        raise ValueError("Wrong fit for diagnostic")
    models = {a: SpanPolicy.from_bundle(load(p)).eval() for a, p in paths.items()}
    worker = TextWorker("modern", device, directory=BASE / "modernbert")
    days, fields = torch.eye(5)[:, None, None], torch.eye(3)[:, None, None]
    counts = {a: defaultdict(Counter) for a in models}
    wording = {a: defaultdict(Counter) for a in models}
    families, _ = inventory_for("fresh")
    for i in range(regs["development_books"]):
        for row in editions("development", regs["development_start"] + i * 2, "fresh"):
            body = row["body"]
            x, g, off = worker.encode(
                body, SERVICES[i % 3].capitalize() + " visitor schedule"
            )
            y = label_bank(body, dict(enumerate(row["full"])), x, g, off)["labels"][
                :, 0
            ]
            if y.tolist() != [row["order"].index(j) for j in range(3)]:
                raise ValueError("Sentence role mismatch")
            x, g = x.float()[None], g[None]
            means, _ = sentence_means(x, g)
            prior = saved[row["book"], row["edit"], ("early", "late")[row["role"]]]
            if (
                prior["body_sha256"] != hashlib.sha256(body.encode()).hexdigest()
                or prior["gold"] != row["gold"]
            ):
                raise ValueError("Different handbook")
            labels = [1 if row["active"][f] else 2 for f in row["order"]]
            for arm, model in models.items():
                head = model.binding
                guessed = head.status(means).argmax(-1)[0].tolist()
                for sentence, role, predicted in zip(
                    body[:-1].split(". "), labels, guessed, strict=True
                ):
                    (phrase,) = [
                        pair[role - 1]
                        for pair in families
                        if pair[role - 1] in sentence
                    ]
                    wording[arm][phrase].update(
                        sentences=1,
                        correct=predicted == role,
                        other=predicted == 0,
                        current=predicted == 1,
                        withdrawn=predicted == 2,
                    )
                for kind in ("learned", "field", "status", "both"):
                    with ExitStack() as hooks:
                        if kind in ("field", "both"):
                            hooks.enter_context(
                                head.field.register_forward_hook(clamp(row["order"]))
                            )
                        if kind in ("status", "both"):
                            hooks.enter_context(
                                head.status.register_forward_hook(clamp(labels))
                            )
                        bank = model.publish(x, g)
                    pred = [
                        model.extract(bank, days[i % 5], f, body, off) for f in fields
                    ]
                    if kind == "learned" and pred != prior["predicted"][arm]:
                        raise ValueError("Learned decision did not reproduce")
                    counts[arm][kind].update(
                        bodies=1,
                        exact=pred == row["gold"],
                        withdrawn_returned=sum(
                            p is not None and g is None
                            for p, g in zip(pred, row["gold"], strict=True)
                        ),
                    )
    write_json(
        ROOT / "results/clock-roles-audit.json",
        {
            "source": file_hash(results),
            "code": file_hash(Path(__file__)),
            "scores": counts,
            "sentence_status_by_phrase": wording,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    audit(a.run, a.device)
