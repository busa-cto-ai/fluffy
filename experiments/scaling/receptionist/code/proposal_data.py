"""Construct paired local revisions and field deletions for proposed-span verification."""

import json
import random
import re

from src.context import Pack

from .corpus import DAYS, FIELDS, ROOT, SERVICES, WORK, partition, schedule
from .listener_review import read
from .local_revision import compose
from .passage_context import VALUE, status_pair
from .retrieval import catalogue
from .support_deletion import remove_field
from .wording_scale_data import DESIGN as WORDINGS

DESIGN = ROOT / "data/proposal-verification.json"
CALLERS = "development-proposal"
VOICES = ("af_sarah", "am_adam")
FORMS = (
    "For a visit on {day}, when does the {site} open?",
    "For a visit on {day}, when does the {site} close?",
    "For a visit on {day}, which room does the {site} use?",
)
CONDITIONS = ("intact", "revised", "requested_deleted", "other_deleted")


def delete_field(variant, slot, split):
    text, gold, _ = variant
    edited, lo, hi = remove_field(text, gold[slot], slot[1], split)
    keys = {}
    for k, fact in gold.items():
        if fact is None or lo <= fact["span"][0] < hi:
            keys[k] = None
            continue
        a, b = fact["span"]
        shift = hi - lo if a >= hi else 0
        a, b = a - shift, b - shift
        if edited[a:b] != fact["value"]:
            raise ValueError("Deletion corrupted another answer")
        keys[k] = {**fact, "span": [a, b]}
    return edited, keys


def books(part):
    cfg, prior = read(DESIGN), read(WORDINGS)
    start, count = cfg[part]
    split = "development" if part == "development" else "train"
    markers = {
        "fit": prior["training_markers"],
        "calibration": prior["calibration"]["markers"],
        "development": cfg["development_markers"],
    }[part]
    for i in range(count):
        field = i % len(FIELDS)
        site = (i // 3 + i % 3) % len(SERVICES)
        day = (i // 9 + i // 3) % len(DAYS)
        for retry in range(32):
            ep = start + 32 * i + retry
            body, gold = schedule(split, ep, 1, site, omit_exception_field=True)
            others = [f for f in range(len(FIELDS)) if f != field and gold[day, f]]
            if gold[day, field] and others:
                break
        else:
            raise ValueError("Could not find a rule with two fields")
        rng = random.Random(f"proposal/{part}/{i}")
        other = rng.choice(others)
        group = (i + i // len(markers)) % len(markers)
        variants = list(
            status_pair(
                split,
                ep,
                body,
                gold,
                markers=markers[group],
                suffix=bool((i // len(markers) + i) % 2),
            )
        )
        n = len(variants[0][2])
        sents = list(re.finditer(r"\S.*?[.!?](?=\s|$)", variants[0][0]))
        pos = variants[0][1][day, field]["span"][0]
        rule = next(j for j, m in enumerate(sents) if m.start() <= pos < m.end()) - (
            len(sents) - 2 * n
        )
        if not 0 <= rule < n:
            raise ValueError("Expected target in the first active edition")
        active = [int(k < n // 2) for k in range(n)]
        rng.shuffle(active)
        initial = compose(ep, variants, active)
        active[rule] ^= 1
        revised = compose(ep, variants, active)
        key = day, field
        versions = [
            initial[:2],
            revised[:2],
            delete_field(initial, key, split),
            delete_field(initial, (day, other), split),
        ]
        target = [keys[key]["value"] if keys[key] else None for _, keys in versions]
        if not (
            target[0]
            and target[1]
            and target[0] != target[1]
            and target[2] is None
            and target[3] == target[0]
        ):
            raise ValueError("Failed targeted counterfactual")
        if any(
            partition(v) != split for text, _ in versions for v in VALUE.findall(text)
        ):
            raise ValueError("Factual value crossed partitions")
        yield ep, site, day, field, versions


def panel_books():
    used = set()
    counts = [0] * len(FIELDS)
    for book in books("development"):
        ep, site, day, field, _ = book
        text = FORMS[field].format(day=DAYS[day], site=SERVICES[site])
        if text in used or counts[field] >= 8:
            continue
        used.add(text)
        counts[field] += 1
        yield (
            book,
            [
                dict(
                    id=f"proposal-{ep}-{voice}",
                    site=site,
                    day=day,
                    field=field,
                    text=text,
                    language="en",
                    speaker=voice,
                    split=CALLERS,
                )
                for voice in VOICES
            ],
        )
    if counts != [8, 8, 8]:
        raise ValueError("Incomplete spoken cohort")


def render():
    from .admission import verify_rows
    from .more_callers import render_rows

    root = WORK / "callers" / CALLERS
    index = ROOT.parents[2] / "datasets/receptionist-v1"
    old = [
        json.loads(line)
        for split in ("train", "train-extra", "development")
        for line in (index / (split + ".jsonl")).read_text().splitlines()
    ]
    rows = [q for _, pair in panel_books() for q in pair]
    if {q["text"] for q in rows} & {r["text"] for r in old} or {
        "kokoro-v1.0/" + v for v in VOICES
    } & {r["voice"] for r in old if r["role"] == "input"}:
        raise ValueError("Expected held-out scripts and caller voices")
    if not (root / "manifest.json").exists():
        render_rows(rows, root)
    actual = read(root / "manifest.json")
    if [{k: r[k] for k in q} for q, r in zip(rows, actual, strict=True)] != rows:
        raise ValueError("Recorded scripts changed")
    path = index / (CALLERS + ".jsonl")
    if not path.exists():
        with path.open("x") as f:
            for r in actual:
                meta = {k: r[k] for k in ("text", "language", "split", "sha256")}
                meta.update(
                    role="input",
                    voice="kokoro-v1.0/" + r["speaker"],
                    wav=f"callers/{CALLERS}/{r['wav']}",
                )
                f.write(json.dumps(meta, sort_keys=True) + "\n")
    verify_rows(CALLERS, "input", actual)


def audio_cases(split):
    if split != "development":
        raise ValueError("Development cohort only")
    for (ep, site, day, field, versions), pair in panel_books():
        pack, sites = catalogue(split, ep, 1)
        src, _ = sites[site]
        for q in pair:
            for i, (text, keys) in enumerate(versions):
                version = 701 + i
                docs = [
                    dict(d, version=version, sections={"entry": text})
                    if d["id"] == src
                    else d
                    for d in pack.docs.values()
                ]
                yield (
                    q,
                    CONDITIONS[i],
                    Pack({"scope": pack.scope, "documents": docs}),
                    dict(
                        scope=pack.scope,
                        source=src,
                        version=version,
                        evidence=keys[day, field],
                    ),
                )
            yield (
                q,
                "empty",
                Pack({"scope": pack.scope, "documents": []}),
                dict(scope=pack.scope, source=None, version=None, evidence=None),
            )


if __name__ == "__main__":
    render()
