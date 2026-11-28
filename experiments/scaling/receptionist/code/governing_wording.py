"""Independently intervene on heading and field wording while preserving facts and labels."""

import argparse
import re
from pathlib import Path

import torch

from .corpus import DAYS, ROOT, write_json
from .evidence import SpanPolicy, TextWorker, label_bank
from .governing_data import CLAUSES, HEADINGS, document
from .governing_fit import assess, training_tensors
from .reasoning_data import BASE
from .weekday_states import load


def rewrite(
    part, ep, layout, edit, headings, clauses, *, heading_forms=None, field_forms=None
):
    src = document(part, ep, layout, edit)
    raw = src["body"].rstrip(".").split(". ")
    altered = list(raw)
    if headings:
        for i, group in enumerate(HEADINGS[part]):
            target = (
                heading_forms[i]
                if heading_forms
                else HEADINGS["fit"][i][ep % len(HEADINGS["fit"][i])]
            )
            for phrase in group:
                for day in DAYS if "{day}" in phrase else ("",):
                    a = phrase.format(day=day)
                    b = target.format(day=day)
                    altered = [s.replace(a, b) for s in altered]
    if clauses:
        target = field_forms or CLAUSES["fit"][ep % len(CLAUSES["fit"])]
        for forms in CLAUSES[part]:
            for i, phrase in enumerate(forms):
                pattern = re.escape(phrase).replace(re.escape("{}"), r"([0-9:]+)")

                def exchange(match, form=target[i]):
                    replacement = form.format(match[1])
                    return (
                        replacement[:1].upper() + replacement[1:]
                        if match[0][0].isupper()
                        else replacement
                    )

                altered = [
                    re.sub(pattern, exchange, s, flags=re.IGNORECASE) for s in altered
                ]
    old_begins = []
    new_begins = []
    old = new = 0
    for a, b in zip(raw, altered, strict=True):
        old_begins.append(old)
        new_begins.append(new)
        old += len(a) + 2
        new += len(b) + 2
    gold = {}
    for key, val in src["gold"].items():
        if val:
            j = next(
                j
                for j, a in enumerate(old_begins)
                if a <= val["span"][0] < a + len(raw[j])
            )
            start = new_begins[j] + altered[j].index(val["value"])
            gold[key] = {
                "value": val["value"],
                "span": [start, start + len(val["value"])],
            }
        else:
            gold[key] = None
    return dict(src, body=". ".join(altered) + ".", gold=gold)


@torch.inference_mode()
def factors(model, rows, device):
    counts = torch.zeros(6, dtype=torch.long, device=device)
    for i in range(0, len(rows), 16):
        z, v, _, scopes, owners, fields = training_tensors(rows[i : i + 16], device)
        scope, links, presence = model.governing.decisions(z, v)
        counts += torch.stack(
            (
                (scope.argmax(-1) == scopes).sum(),
                scopes.new_tensor(scopes.numel()),
                ((links.argmax(-1) == owners) & v).sum(),
                v.sum(),
                (((presence > 0) == fields.bool()) & v[:, :, None]).sum(),
                v.sum() * fields.shape[-1],
            )
        )
    return dict(
        zip(
            ("scope", "scope_total", "owner", "owner_total", "field", "field_total"),
            counts.tolist(),
            strict=True,
        )
    )


def evaluate(run, device):
    worker = TextWorker("modern", device, directory=BASE / "modernbert")
    model = SpanPolicy.from_bundle(load(run / "supervised/reader.pt")).to(device).eval()
    out = {}
    original = load(run / "development.pt")["rows"]
    for h, c, name in (
        (False, False, "original"),
        (True, False, "heading"),
        (False, True, "clauses"),
        (True, True, "both"),
    ):
        rows = []
        for r in original:
            if name == "original":
                rows.append(r)
                continue
            q = rewrite("development", r["episode"], r["layout"], r["edit"], h, c)
            x, g, offsets = worker.encode(
                q["body"], title=q["site"].capitalize() + " visitor schedule"
            )
            updated = label_bank(q["body"], q["gold"], x, g, offsets)
            if not torch.equal(updated["labels"][:, 0], r["labels"][:, 0]):
                raise ValueError("The wording intervention moved a supporting sentence")
            rows.append({**r, **updated})
        out[name] = {
            "decisions": factors(model, rows, device),
            "results": assess(model, rows, device),
        }
    out["fit_decisions"] = factors(model, load(run / "fit.pt")["rows"], device)
    write_json(ROOT / "results/governing-rule-wording.json", out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    evaluate(a.run, a.device)
