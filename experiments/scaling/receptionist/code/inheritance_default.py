"""Intervene on the reader route when human branch requests have one ordinary rule."""

import argparse
from collections import defaultdict
from pathlib import Path

import torch

from .corpus import DAYS, FIELDS, ROOT, write_json
from .default_rule_audio import fresh_books
from .evidence import SpanPolicy, TextWorker
from .hours_data import HUMAN
from .listener_review import read
from .reasoning_data import BASE
from .weekday_states import load


@torch.inference_mode()
def audit(run, device):
    worker = TextWorker("modern", device, directory=BASE / "modernbert")
    models = {
        k: SpanPolicy.from_bundle(load(p)).eval().to(device)
        for k, p in (
            ("original", run / "reader.pt"),
            ("wording", run / "wording/reader.pt"),
        )
    }
    summary = {}
    for arm, model in models.items():
        counts = defaultdict(
            lambda: {
                "both_editions": 0,
                "recognized_both_editions": 0,
                "deleted_correct": 0,
            }
        )
        mode = defaultdict(int)
        callers = read(HUMAN)["rows"]
        recognized = 0
        for i, caller in enumerate(callers):
            traced = {
                r["edit"]: r["trace"]
                for r in read(run / "human/learned" / (caller["id"] + ".json"))
            }
            recognized += traced["original"]["field"] == "hours"
            matched = defaultdict(list)
            for edit, pack, gold in fresh_books(i):
                if edit == "empty":
                    continue
                doc = pack.docs[gold["source"]]
                body = doc["sections"]["entry"]
                x, g, offsets = worker.encode(body, doc["title"], "entry")
                x = x.float()[None].to(device)
                g = g[None].to(device)
                feat, v, parent, left, right = model.context(x, g)
                a, p, h, t, res = model.policy(feat, v)
                mode["ordinary"] += int(a.argmax(-1) == 0)
                mode["all"] += 1
                normal = model.policy.resolve((a, p, h, t, res), parent)
                base = t.softmax(-1)[:, :1].expand(-1, 5, -1, -1).flatten(1, 2)
                got_day = DAYS.index(traced[edit]["day"])
                days = torch.eye(5, device=device)[got_day].view(1, 1, 5)
                mask = normal.new_zeros(normal.shape)
                mask[:, :, 0] = 1.0
                for f in (0, 1):
                    wanted = gold["spans"][FIELDS[f]]
                    if wanted:
                        ix = next(
                            j
                            for j, (lo, hi) in enumerate(offsets)
                            if lo <= wanted["span"][0] < hi
                        )
                        mask[:, f::3, :] = 0
                        mask[:, f::3, int(g[0, ix]) + 1] = 1.0
                for name, prob in (
                    ("native", normal),
                    ("general", (parent + res).softmax(-1)),
                    ("ordinary_pointer", base),
                    ("given_field_sentence", mask),
                ):
                    bank = (prob.transpose(1, 2), left, right, v, g)
                    spans = [
                        model.extract(
                            bank,
                            days,
                            torch.eye(3, device=device)[f].view(1, 1, 3),
                            body,
                            offsets,
                        )
                        for f in (0, 1)
                    ]
                    correct = all(
                        (dict(z, span=list(z["span"])) if z else None)
                        == gold["spans"][FIELDS[f]]
                        for f, z in enumerate(spans)
                    )
                    if edit == "deleted":
                        counts[name]["deleted_correct"] += correct
                    else:
                        matched[name].append(correct)
            for name, rs in matched.items():
                counts[name]["both_editions"] += all(rs)
                counts[name]["recognized_both_editions"] += (
                    all(rs) and traced["original"]["field"] == "hours"
                )
        summary[arm] = {
            "mode": dict(mode),
            "measures": dict(counts),
            "callers": len(callers),
            "recognized": recognized,
        }
    write_json(ROOT / "results/inheritance-ordinary-route.json", summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--device", default="cpu")
    a = p.parse_args()
    audit(a.run, a.device)
