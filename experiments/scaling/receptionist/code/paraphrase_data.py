"""Keep handbook facts and sentence positions fixed across rewordings and edition swaps."""

import argparse
import fcntl
import random
from pathlib import Path

import torch

from src.admission import file_hash
from src.context import Pack

from .corpus import ROOT, SERVICES, partition, questions, schedule
from .evidence import TextWorker, label_bank
from .fact_rank_data import interleave
from .listener_review import read
from .passage_context import VALUE, status_pair
from .reasoning_data import BASE
from .refine_voice import atomic_save
from .retrieval import catalogue
from .wording_scale_data import DESIGN as PREVIOUS
from .wording_scale_data import manifest_row
from .wording_scale_review import shape

DESIGN = ROOT / "data/paraphrase-agreement.json"


def books(part):
    cfg, previous = read(DESIGN), read(PREVIOUS)
    spec = cfg[part]
    split = "development" if part == "development" else "train"
    descriptions = {
        "fit": previous["training_markers"],
        "calibration": previous["calibration"]["markers"],
        "development": cfg["new_descriptions"],
    }[part]
    n = len(descriptions)
    for i in range(spec["count"]):
        ep = spec["first"] + i
        cycle, j = divmod(i, n)
        order = list(range(n))
        random.Random(f"paraphrase/{part}/{cycle}").shuffle(order)
        groups = (order[j], order[(j + 1 + cycle % (n - 1)) % n])
        site = i % len(SERVICES)
        body, gold = schedule(split, ep, 1, site, omit_exception_field=bool(i // 4 % 2))
        views = []
        for group in groups:
            variants = status_pair(
                split,
                ep,
                body,
                gold,
                markers=descriptions[group],
                suffix=bool((i + cycle) % 2),
            )
            cases = []
            for rev, (text, keys, stale) in enumerate(variants):
                if part != "fit" or i // 2 % 2:
                    text, keys, stale = interleave(ep, text, keys, stale)
                if any(partition(v) != split for v in VALUE.findall(text)):
                    raise ValueError("Factual value crossed its partition")
                cases.append((ep, rev, group, site, text, keys, stale))
            views.append(cases)
        for a, b in zip(*views, strict=True):
            if a[2] == b[2] or shape(a, descriptions) != shape(b, descriptions):
                raise ValueError(
                    "Paraphrasing changed a rule, fact or physical position"
                )
        yield views


def prepare(run, device):
    worker = TextWorker("modern", device, directory=BASE / "modernbert")
    common = {
        "design": file_hash(DESIGN),
        "previous": file_hash(PREVIOUS),
        "builder": file_hash(Path(__file__)),
        "encoder": file_hash(BASE / "modernbert/model.safetensors"),
        "tokenizer": file_hash(BASE / "modernbert/tokenizer.json"),
    }
    for part in ("fit", "calibration", "development"):
        dest = run / (part + ".pt")
        prov = {**common, "part": part}
        if dest.exists():
            if (
                torch.load(dest, map_location="cpu", weights_only=True)["provenance"]
                != prov
            ):
                raise ValueError("Different passage cache recipe")
            continue
        rows, manifest = [], []
        for views in books(part):
            for view, variants in enumerate(views):
                for case in variants:
                    ep, rev, group, site, text, gold, stale = case
                    x, g, bounds = worker.encode(
                        text, title=f"{SERVICES[site].capitalize()} visitor schedule"
                    )
                    row = label_bank(text, gold, x, g, bounds)
                    starts = [
                        a
                        for t, (a, _) in enumerate(bounds)
                        if not t or g[t] != g[t - 1]
                    ]
                    row.update(
                        episode=ep,
                        revision=rev,
                        view=view,
                        marker_group=group,
                        family="revision",
                        stale=torch.tensor(
                            [any(a <= s < b for a, b in stale) for s in starts]
                        ),
                    )
                    rows.append(row)
                    manifest.append({**manifest_row(case), "view": view})
            for a, b in zip(rows[-4:-2], rows[-2:], strict=True):
                if not torch.equal(a["stale"], b["stale"]) or not torch.equal(
                    a["labels"][:, 0], b["labels"][:, 0]
                ):
                    raise ValueError(
                        "The physical sentence indices no longer correspond"
                    )
        atomic_save({"provenance": prov, "rows": rows, "manifest": manifest}, dest)


def audio_cases(split):
    if split != "development":
        raise ValueError("Development-only replay")
    scripts = list(questions(split))
    used = set()
    cfg = read(DESIGN)
    counts = [[0, 0] for _ in cfg["new_descriptions"]]
    for views in books("development"):
        ep, _, group, site, _, gold, _ = views[0][0]
        for supported, limit in ((False, 1), (True, 3)):
            if counts[group][int(supported)] == limit:
                continue
            candidates = [
                q
                for q in scripts
                if q["site"] == site
                and q["id"] not in used
                and bool(gold[q["day"], q["field"]]) == supported
            ]
            if not candidates:
                continue
            q = random.Random(f"paraphrase/call/{ep}").choice(candidates)
            used.add(q["id"])
            counts[group][int(supported)] += 1
            pack, sites = catalogue(split, ep, 1)
            source, _ = sites[site]
            for view, variants in enumerate(views):
                for _, rev, _, _, text, keys, _ in variants:
                    version = 501 + 2 * view + rev
                    docs = [
                        dict(d, version=version, sections={"entry": text})
                        if d["id"] == source
                        else d
                        for d in pack.docs.values()
                    ]
                    yield (
                        q,
                        f"view{view}-edition{rev}",
                        Pack({"scope": pack.scope, "documents": docs}),
                        {
                            "source": source,
                            "version": version,
                            "evidence": keys[q["day"], q["field"]],
                            "scope": pack.scope,
                        },
                    )
            yield (
                q,
                "empty",
                Pack({"scope": pack.scope, "documents": []}),
                {
                    "source": None,
                    "version": None,
                    "evidence": None,
                    "scope": pack.scope,
                },
            )
            break
    if any(c != [1, 3] for c in counts) or len(used) != 32:
        raise ValueError("Incomplete factual and missing audio cohort")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    a.run.mkdir(exist_ok=True, parents=True)
    with (a.run / "cache.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        prepare(a.run, a.device)
