"""Fit an edition direction from changed descriptions, then calibrate its inference weight."""

import argparse
import fcntl
from collections import Counter
from pathlib import Path

import torch
from torch.nn.utils.rnn import pad_sequence

from src.admission import file_hash

from .corpus import ROOT, write_json
from .edition_margin import EditionMarginRanker
from .evidence import SpanPolicy
from .fact_rank_fit import PARENT, Bank, score
from .listener_review import read
from .paraphrase_audio import audit, endpoints, replay
from .paraphrase_fit import load
from .paraphrase_review import assess, by_book
from .refine_voice import atomic_save
from .wording_scale_fit import retention

DESIGN = ROOT / "data/edition-margin.json"
ARM = "edition-margin"


def means(row):
    g = row["g"]
    return EditionMarginRanker.means(row["x"].float()[None], g[None], int(g.max()) + 1)[
        0
    ]


def differences(rows):
    features = []
    for a, b in zip(rows[::2], rows[1::2], strict=True):
        if (a["episode"], a["view"], a["revision"] + 1) != (
            b["episode"],
            b["view"],
            b["revision"],
        ):
            raise ValueError(
                "Need the same wording and physical sentences across edition changes"
            )
        changed = a["stale"] != b["stale"]
        sign = b["stale"][changed].float() * 2 - 1
        features.append((means(a) - means(b))[changed] * sign[:, None])
    return torch.cat(features)


def calibrate(rows, direction, original, base, device, scales):
    sources = {"revision": rows, **retention("calibration")}
    bank = Bank(base, sources, device)
    ratings = [means(r) @ direction for subset in sources.values() for r in subset]
    status = pad_sequence(ratings, batch_first=True).to(device)
    results = []
    for scale in scales:
        counts = {}
        for family, ids in bank.indices.items():
            scores = EditionMarginRanker.adjust(
                bank.logits(original, ids), bank.valid[ids], status[ids], scale
            )
            counts[family] = score(scores, bank, ids, paired=family == "revision")
            if family == "revision":
                y = bank.target[ids]
                exact = (scores.argmax(-1) - 1 == y) & (y >= 0) & bank.bounds[ids]
                counts["all_four_exact"] = int(
                    exact.reshape(-1, 4, y.size(-1)).all(1).sum()
                )
        results.append({"scale": scale, **counts})
    eligible = [
        r
        for r in results
        if all(
            r[k]["exact"] >= results[0][k]["exact"]
            and r[k]["abstain"] >= results[0][k]["abstain"]
            for k in ("ordinary", "archive")
        )
    ]
    return max(eligible, key=lambda r: (r["all_four_exact"], -r["scale"]))[
        "scale"
    ], results


@torch.no_grad()
def fit(run, device):
    cfg = read(DESIGN)
    source = endpoints(run)["original"]
    bundle = torch.load(source, weights_only=True, map_location="cpu")
    original = SpanPolicy.from_bundle(bundle).eval().to(device)
    base = (
        SpanPolicy.from_bundle(
            torch.load(PARENT, weights_only=True, map_location="cpu")
        )
        .eval()
        .to(device)
    )
    x = differences(load(run, "fit")["rows"]).double()
    gram = x.T @ x / len(x)
    ridge = cfg["ridge_relative_to_mean_covariance_diagonal"] * gram.diag().mean()
    w = torch.linalg.solve(
        gram + ridge * torch.eye(gram.size(0), dtype=gram.dtype), 2 * x.mean(0)
    ).float()
    rows = load(run, "calibration")["rows"]
    selected, curve = calibrate(rows, w, original, base, device, cfg["scales"])
    cal = differences(rows) @ w
    settings = {
        "design": file_hash(DESIGN),
        "trainer": file_hash(Path(__file__)),
        "implementation": file_hash(ROOT / "code/edition_margin.py"),
        "parent": file_hash(source),
        "fit": file_hash(run / "fit.pt"),
        "calibration": file_hash(run / "calibration.pt"),
    }
    receipt = {
        "settings": settings,
        "training_sentences": len(x),
        "features": len(w),
        "ridge": float(ridge),
        "fit_direction_correct": float(((x @ w.double()) > 0).double().mean()),
        "calibration_direction_correct": float((cal > 0).float().mean()),
        "scale": selected,
        "curve": curve,
    }
    folder = run / ARM
    folder.mkdir(exist_ok=True)
    path = folder / "reader.pt"
    weights = {**bundle["weights"], "edition_direction.weight": w[None]}
    if path.exists():
        old = torch.load(path, weights_only=True, map_location="cpu")
        if (
            old["edition_margin_scale"] != selected
            or old["margin_fit"] != settings
            or any(not torch.equal(old["weights"][k], v) for k, v in weights.items())
        ):
            raise ValueError("A repeat fit produced a different endpoint")
    else:
        atomic_save(
            {
                **bundle,
                "weights": weights,
                "edition_margin_scale": selected,
                "margin_fit": settings,
            },
            path,
        )
    write_json(folder / "selection.json", {**receipt, "weights": file_hash(path)})


def review(run, device):
    folder = run / ARM
    spec = read(folder / "selection.json")
    path = folder / "reader.pt"
    if (
        spec["settings"]["design"] != file_hash(DESIGN)
        or file_hash(path) != spec["weights"]
    ):
        raise ValueError("Different status probe or calibration selection")
    assess(run, ARM, device, path=path)
    replay(run, ARM, device, weight=path)
    paths = {"original": endpoints(run)["original"], ARM: path}
    recordings = audit(run, paths)
    scores = {}
    for name in paths:
        scores[name] = dict(
            sum(by_book(read(run / name / "written.json")).values(), Counter())
        )
    weight = torch.load(path, weights_only=True, map_location="cpu")["weights"][
        "edition_direction.weight"
    ]
    signed = differences(load(run, "development")["rows"]) @ weight[0]
    write_json(
        ROOT / "results/edition-margin.json",
        {
            "selection": spec,
            "development_direction_correct": int((signed > 0).sum()),
            "development_direction_total": len(signed),
            "written": scores,
            "audio": recordings,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--device", default="cuda")
    p.add_argument("--review", action="store_true")
    a = p.parse_args()
    with (a.run / "edition-margin.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        (review if a.review else fit)(a.run, a.device)
