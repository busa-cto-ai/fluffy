"""Can a fixed linear probe read the spoken color before and after the question?"""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import torch

from src.admission import Admission, file_hash
from src.codec import MimiCodec
from src.context import Pack, Role
from src.prepare import encode
from src.replay import load_policy
from src.stream import Stream

from .build import speech, ticks
from .crossed_panel import EXPERIMENT
from .evaluate import write


def states(model, codec, path, row, *, include_projection=False):
    question = row["transcript"].split(". ")[1]
    question_start = row["prompt_end_tick"] - ticks(speech(row["speaker"], question))
    cutoffs = {
        question_start - row["gap_ticks"] - 1: "statement_end",
        row["prompt_end_tick"] + 3: "response_onset",
    }
    if "speech_intervals" in row:
        assert max(cutoffs) == row["speech_intervals"][0][0]
    user, _ = encode(codec, path)
    stream = Stream(
        model,
        Pack({"scope": "b1", "documents": []}),
        Role(1, "", ""),
        clock_events=True,
    )
    result = {}
    try:
        for t, codes in enumerate(user[: max(cutoffs) + 1].cuda()):
            stream.step(codes, dispatch=False)
            if t in cutoffs:
                speech_state = stream.last[5]
                point = cutoffs[t]
                result[point] = speech_state[0].double().cpu()
                if include_projection:
                    depth = model.depth_start(speech_state)
                    torch.testing.assert_close(
                        model.book_heads[0](depth),
                        stream.last[-1][:, 0],
                        rtol=0,
                        atol=0,
                    )
                    result[point + "_projected"] = depth[0].double().cpu()
            # Equal quiet assistant history up to each cutoff, including when the
            # model would have spoken early. No target reply enters the features.
            stream.previous = torch.full_like(stream.previous, model.c.vocab)
    finally:
        stream.close()
    assert all(name in result for name in cutoffs.values())
    return result


def classify(train, test, point):
    x = torch.stack([r[point] for r in train])
    labels = torch.tensor(
        [1.0 if r["expected"] == "blue" else -1.0 for r in train], dtype=x.dtype
    )
    assert labels.mean() == 0
    center = x.mean(0)
    x = x - center
    gram = x @ x.T
    penalty = 0.01 * gram.diagonal().mean()
    dual = torch.linalg.solve(
        gram + penalty * torch.eye(len(train), dtype=x.dtype), labels
    )
    weight = x.T @ dual
    rows = []
    for r in test:
        score = float((r[point] - center) @ weight)
        rows.append(
            {
                "session": r["session_id"],
                "expected": r["expected"],
                "predicted": "blue" if score >= 0 else "red",
                "score": score,
            }
        )
    return rows


def summarize(rows):
    pairs = defaultdict(list)
    for r in rows:
        pairs[r["session"].rsplit("-", 1)[0]].append(r)
    assert all(
        len(p) == 2 and {r["expected"] for r in p} == {"red", "blue"}
        for p in pairs.values()
    )
    return {
        "words": len(rows),
        "correct_words": sum(r["predicted"] == r["expected"] for r in rows),
        "pairs": len(pairs),
        "correct_pairs": sum(
            all(r["expected"] == r["predicted"] for r in p) for p in pairs.values()
        ),
        "cases": rows,
    }


@torch.inference_mode()
def run(args):
    fit = json.loads((EXPERIMENT / "results/phrasing-fit-01/fit.json").read_text())
    assert file_hash(args.checkpoint) == fit["checkpoint_sha256"]
    model = load_policy(SimpleNamespace(checkpoint=args.checkpoint, device="cuda"))
    codec = MimiCodec("cuda")
    admission = Admission()
    sets = {}
    report = {
        "checkpoint_sha256": fit["checkpoint_sha256"],
        "manifest_sha256": {},
        "cutoffs": {},
    }
    for split, root, kind, expected_hash in (
        ("train", args.data, "paired", fit["train_manifest_additions_sha256"]),
        (
            "evaluation",
            EXPERIMENT / "data/reserved-phrasing",
            "input",
            fit["reserved_manifest_sha256"],
        ),
    ):
        manifest = root / "manifest.jsonl"
        assert file_hash(manifest) == expected_hash
        report["manifest_sha256"][split] = expected_hash
        sets[split] = []
        for line in manifest.read_text().splitlines():
            r = json.loads(line)
            admission.source(root, r, {kind}, {split})
            sets[split].append(
                r | states(model, codec, root / r.get("wav", r.get("user_wav")), r)
            )
    train = sets["train"]
    for point in ("statement_end", "response_onset"):
        held_forms = []
        for family in sorted({r["family"] for r in train}):
            held_forms.extend(
                classify(
                    [r for r in train if r["family"] != family],
                    [r for r in train if r["family"] == family],
                    point,
                )
            )
        report["cutoffs"][point] = {
            "training": summarize(classify(train, train, point)),
            "leave_training_form_out": summarize(held_forms),
            "reserved": summarize(classify(train, sets["evaluation"], point)),
        }
    write(args.out, report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("work/b1-phrasing/clean-train"))
    p.add_argument(
        "--checkpoint", type=Path, default=Path("runs/b1-phrasing-01/fit/last.pt")
    )
    p.add_argument("--out", type=Path, required=True)
    run(p.parse_args())
