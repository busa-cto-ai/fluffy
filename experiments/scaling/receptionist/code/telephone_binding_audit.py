"""Clamp the sentence field or status at publication to localize the reader's span errors."""

import argparse
import re
from collections import Counter
from contextlib import ExitStack
from pathlib import Path

import torch
from torch.nn import functional as F

from src.admission import file_hash

from .corpus import DAYS, FIELDS, ROOT, SERVICES, write_json
from .field_binding_data import CONFIG
from .listener_review import read
from .reasoning_data import BASE
from .recorded_fields import READER
from .scope_reader import sentence_means
from .session import Receptionist
from .telephone_views_eval import panels, weight
from .telephone_views_reader import move_status


def labels(body, cfg):
    fields, status = [], []
    for line in body.removesuffix(".").split(". "):
        if line.startswith("Every weekday, "):
            fact, notice = (
                line.removeprefix("Every weekday, ").removesuffix(")").split(" (")
            )
        else:
            notice, fact = line.split(": every weekday, ")
        pattern = re.sub(r"\d{2}:\d{2}|\d{3}", "{}", fact)
        (field,) = {
            i
            for family in cfg["fields"]
            for i, phrase in enumerate(family)
            if phrase == pattern
        }
        (role,) = {
            i + 1
            for pair in cfg["status"]
            for i, phrase in enumerate(pair)
            if phrase == notice
        }
        fields.append(field)
        status.append(role)
    if sorted(fields) != list(range(len(FIELDS))):
        raise ValueError("Expected one sentence for each field")
    return fields, status


def clamp(target):
    def replace(_module, _args, logits):
        if logits.shape[1] != len(target):
            raise ValueError("Unexpected number of sentences")
        return F.one_hot(
            torch.tensor([target], device=logits.device), logits.shape[-1]
        ).to(logits.dtype)

    return replace


@torch.inference_mode()
def audit(run, device):
    expected = read(ROOT / "results/telephone-views-reader.json")
    parent = run / "reader-weekdays.json"
    if file_hash(parent) != expected["rows"]:
        raise ValueError("Different original passage study")
    saved = {(r["caller"], r["edit"]): r for r in read(parent)}
    engine = Receptionist(
        weight(run, "field-oracle"),
        BASE / "retrieval.pt",
        READER,
        device=device,
        reader_query="top1",
        assets=BASE,
    )
    if engine.checkpoints != expected["weights"]:
        raise ValueError("Grounding weights changed")
    rules = read(CONFIG)
    head = engine.reader.binding
    day = torch.eye(len(DAYS), device=device)[0][None, None]
    field = torch.eye(len(FIELDS), device=device)
    office = torch.eye(len(SERVICES), device=device)[:1]
    counts = {}
    for _, row, _, cases, _ in panels(True):
        for edit, pack, gold in cases:
            if edit == "empty":
                continue
            for layout, (hb, ref) in (
                ("original", (pack, gold)),
                ("moved", move_status(pack, gold)),
            ):
                passage, trace = engine.tools.lookup(hb, office)
                if (trace.get("source"), trace.get("version")) != (
                    ref["source"],
                    ref["version"],
                ):
                    raise ValueError("Wrong passage for sentence intervention")
                x, g, off = engine.text.encode(
                    passage.text, title=passage.row.title, section=passage.section
                )
                x, g = x.float().to(device)[None], g.to(device)[None]
                means, valid = sentence_means(x, g)
                target_field, target_status = labels(passage.text, rules)
                if not valid.all() or len(target_field) != valid.size(1):
                    raise ValueError("Gold sentence boundaries differ")
                # Verify that token group i covers the literal in gold sentence i.
                for i, line in enumerate(passage.text.removesuffix(".").split(". ")):
                    value = re.search(r"\d{2}:\d{2}|\d{3}", line)[0]
                    a = passage.text.index(value)
                    if not any(
                        lo <= a < hi and int(g[0, k]) == i
                        for k, (lo, hi) in enumerate(off)
                    ):
                        raise ValueError("Wrong token/field alignment")
                c = counts.setdefault(layout, Counter())
                c.update(
                    bodies=1,
                    sentences=len(target_field),
                    incorrect_field=sum(
                        a != b
                        for a, b in zip(
                            head.field(means).argmax(-1)[0].tolist(),
                            target_field,
                            strict=True,
                        )
                    ),
                    incorrect_status=sum(
                        a != b
                        for a, b in zip(
                            head.status(means).argmax(-1)[0].tolist(),
                            target_status,
                            strict=True,
                        )
                    ),
                )
                for name in ("learned", "field", "status", "both"):
                    with ExitStack() as stack:
                        if name in ("field", "both"):
                            stack.enter_context(
                                head.field.register_forward_hook(clamp(target_field))
                            )
                        if name in ("status", "both"):
                            stack.enter_context(
                                head.status.register_forward_hook(clamp(target_status))
                            )
                        bank = engine.reader.publish(x, g)
                    guess = {
                        f: engine.reader.extract(
                            bank, day, field[i][None, None], passage.text, off
                        )
                        for i, f in enumerate(FIELDS[:2])
                    }
                    if (
                        name == "learned"
                        and guess
                        != saved[row["id"], edit]["layouts"][layout]["days"]["Monday"]
                    ):
                        raise ValueError("Original reader output did not reproduce")
                    c[name + "_exact"] += guess == ref["spans"]
                    c[name + "_withdrawn_field_returned"] += any(
                        v is not None and ref["spans"][f] is None
                        for f, v in guess.items()
                    )
    write_json(
        ROOT / "results/telephone-views-binding-audit.json",
        {
            "weights": engine.checkpoints,
            "reader_study": expected["rows"],
            "code": file_hash(Path(__file__)),
            "scores": counts,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    audit(a.run, a.device)
