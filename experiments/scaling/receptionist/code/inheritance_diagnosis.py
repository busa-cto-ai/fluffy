"""Intervene on one reader decision at a time, keeping token states and copying fixed."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import torch
from torch.nn import functional as F

from .corpus import ROOT, write_json
from .evidence import SpanPolicy, collate
from .weekday_states import load


@torch.inference_mode()
def audit(run, device, folder=None):
    folder = folder or run
    reader = SpanPolicy.from_bundle(load(folder / "reader.pt")).to(device).eval()
    totals = {}
    for part in ("fit", "development"):
        rows = load(run / (part + ".pt"))["rows"]
        if part == "fit":
            rows = (
                rows[::4] + rows[1::4]
            )  # both inline editions of each training schedule
        decisions = Counter()
        wording = defaultdict(Counter)
        pairs = defaultdict(dict)
        for r in rows:
            x, g, y, _, _ = collate([r], device)
            ft, v, parent, left, right = reader.context(x, g)
            a, p, h, t, res = reader.policy(ft, v)
            expected_mode = r["permit"]
            instr = r["body"].rstrip(".").split(". ")[r["policy_sentence"] - 1]
            seen = int(a.argmax(-1)) > 0
            recognized = int(a.argmax(-1)) == r["policy_sentence"]
            permission = int(p.argmax(-1)) == expected_mode
            for c in (decisions, wording[instr]):
                c["editions"] += 1
                c["explicit"] += seen
                c["directive_sentence"] += recognized
                c["permission"] += permission
                c["both"] += seen and permission
            flips = r["flips"].nonzero().flatten().tolist()
            if not flips:
                continue
            for name in (
                "observed",
                "directive_present",
                "policy",
                "day_and_base",
                "field_pointers",
                "policy_and_anchors",
                "all",
            ):

                def categorical(labels, classes):
                    return F.one_hot(labels, classes).float() * 30

                oracle_policy = name in ("policy", "policy_and_anchors", "all")
                a1 = (
                    categorical(
                        torch.tensor([r["policy_sentence"]], device=device), a.size(-1)
                    )
                    if oracle_policy or name == "directive_present"
                    else a
                )
                p1 = (
                    categorical(torch.tensor([r["permit"]], device=device), 2)
                    if oracle_policy
                    else p
                )
                h1 = (
                    categorical(r["anchors"][None].to(device), h.size(-1))
                    if name in ("day_and_base", "policy_and_anchors", "all")
                    else h
                )
                t1 = (
                    categorical(r["pointers"][None].to(device), t.size(-1))
                    if name in ("field_pointers", "all")
                    else t
                )
                scores = reader.policy.resolve((a1, p1, h1, t1, res), parent)
                bank = (scores.transpose(1, 2), left, right, v, g)
                for idx in flips:
                    d = F.one_hot(torch.tensor([[idx // 3]], device=device), 5).float()
                    f = F.one_hot(torch.tensor([[idx % 3]], device=device), 3).float()
                    result = reader.extract(bank, d, f, r["body"], r["offsets"])
                    _, i, j = y[0, idx].tolist()
                    expected = (
                        None if i < 0 else [r["offsets"][i][0], r["offsets"][j][1]]
                    )
                    key = (r["episode"], r["layout"], idx)
                    pairs[name].setdefault(key, {})[r["permit"]] = (
                        list(result["span"]) if result else None
                    ) == expected
        totals[part] = {
            "decisions": decisions,
            "by_instruction": dict(wording),
            "paired": {
                name: {"both": sum(x[0] and x[1] for x in m.values()), "total": len(m)}
                for name, m in pairs.items()
            },
        }
    marker = "" if folder == run else "-" + folder.name
    write_json(ROOT / f"results/inheritance-diagnosis{marker}.json", totals)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--folder", type=Path)
    p.add_argument("--device", default="cpu")
    a = p.parse_args()
    audit(a.run, a.device, a.folder)
