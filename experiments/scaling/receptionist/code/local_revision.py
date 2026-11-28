"""Change one handbook rule while retaining the other applicable editions and facts."""

import argparse
import json
import random
import re
from bisect import bisect_right
from collections import Counter, defaultdict
from pathlib import Path

from src.admission import file_hash
from src.context import Pack

from .corpus import DAYS, FIELDS, ROOT, SERVICES, WORK, questions, schedule, write_json
from .fact_rank_data import interleave
from .listener_review import read
from .paraphrase_audio import audit, endpoints, replay
from .paraphrase_data import audio_cases as earlier_calls
from .passage_context import status_pair
from .retrieval import catalogue

DESIGN = ROOT / "data/local-rule-revision.json"
PANEL = "local-rule-revision"


def compose(ep, variants, active):
    """Choose one applicable edition per rule pair and remap each surviving value span."""
    ordered = [list(re.finditer(r"\S.*?[.!?](?=\s|$)", v[0])) for v in variants]
    n = len(active)
    prefix = len(ordered[0]) - 2 * n
    starts = [[m.start() for m in sentences] for sentences in ordered]
    stale_starts = [{a for a, _ in v[2]} for v in variants]
    if prefix < 0 or any(
        len(v[2]) != n or " ".join(m[0] for m in seq) != v[0]
        for seq, v in zip(ordered, variants, strict=True)
    ):
        raise ValueError("Expected two complete parallel editions")
    parts, stale, shifts = [], [], []
    cursor = 0
    for j in range(len(ordered[0])):
        v = 0 if j < prefix else active[(j - prefix) % n]
        m = ordered[v][j]
        parts.append(m[0])
        shifts.append(cursor - m.start())
        if m.start() in stale_starts[v]:
            stale.append((cursor, cursor + len(m[0])))
        cursor += len(m[0]) + 1
    text = " ".join(parts)
    gold = {}
    for slot, orig in variants[0][1].items():
        if orig is None:
            gold[slot] = None
            continue
        j = bisect_right(starts[0], orig["span"][0]) - 1
        rule = (j - prefix) % n
        v = active[rule]
        key = variants[v][1][slot]
        a, b = key["span"]
        pos = bisect_right(starts[v], a) - 1
        if (pos - prefix) % n != rule:
            raise ValueError("Editions disagree on the physical rule")
        a, b = a + shifts[pos], b + shifts[pos]
        if text[a:b] != key["value"] or any(x <= a < y for x, y in stale):
            raise ValueError("The selected span is not a current fact")
        gold[slot] = {**key, "span": [a, b]}
    return interleave(ep, text, gold, stale)


def variants(ep, site, i, descriptions):
    body, original = schedule(
        "development", ep, 1, site, omit_exception_field=bool(i // 2 % 2)
    )
    rng = random.Random(f"partial-revision/{ep}")
    views = []
    for w, markers in enumerate(descriptions):
        base = list(
            status_pair(
                "development", ep, body, original, markers=markers, suffix=bool(i % 2)
            )
        )
        n = len(base[0][2])
        if w == 0:
            if n < 3:
                raise ValueError("A partial revision needs at least three rules")
            active = [int(j < n // 2) for j in range(n)]
            rng.shuffle(active)
            changed = rng.randrange(n)
            after = active.copy()
            after[changed] = 1 - after[changed]
        views.append([compose(ep, base, v) for v in (active, after)])
    return views


def cases(split):
    if split != "development":
        raise ValueError("Development recordings only")
    cfg = read(DESIGN)
    admitted = {
        r["id"]: r["sha256"] for r in read(WORK / "callers" / split / "manifest.json")
    }
    used = {admitted[q["id"]] for q, *_ in earlier_calls(split)}
    scripts = list(questions(split))
    markers = cfg["descriptions"]
    counts = Counter()
    limits = {"changed": 2, "retained": 1, "missing": 1}
    for i in range(cfg["book_pool"]):
        ep = cfg["first_handbook"] + i
        cycle, marker = divmod(i, len(markers))
        site = (marker + cycle) % len(SERVICES)
        pair = (
            markers[marker],
            markers[(marker + 1 + cycle % (len(markers) - 1)) % len(markers)],
        )
        views = variants(ep, site, i, pair)
        options = defaultdict(list)
        for q in scripts:
            if q["site"] != site or admitted[q["id"]] in used:
                continue
            facts = [
                None if (v := entry[1][q["day"], q["field"]]) is None else v["value"]
                for group in views
                for entry in group
            ]
            if facts[:2] != facts[2:] or (facts[0] is None) != (facts[1] is None):
                raise ValueError("A rewording changed the fact or its support")
            kind = (
                "missing"
                if facts[0] is None
                else ("retained" if facts[0] == facts[1] else "changed")
            )
            options[kind].append(q)
        for kind, limit in limits.items():
            if counts[marker, kind] >= limit or not options[kind]:
                continue
            q = random.Random(f"local-rule-recording/{ep}").choice(options[kind])
            counts[marker, kind] += 1
            used.add(admitted[q["id"]])
            pack, sites = catalogue(split, ep, 1)
            source, _ = sites[site]
            meta = {"scope": pack.scope, "intervention": kind}
            for w, group in enumerate(views):
                for e, (text, keys, _) in enumerate(group):
                    version = 601 + 2 * w + e
                    docs = [
                        dict(d, version=version, sections={"entry": text})
                        if d["id"] == source
                        else d
                        for d in pack.docs.values()
                    ]
                    yield (
                        q,
                        f"view{w}-edition{e}",
                        Pack({"scope": pack.scope, "documents": docs}),
                        {
                            **meta,
                            "source": source,
                            "version": version,
                            "evidence": keys[q["day"], q["field"]],
                        },
                    )
            yield (
                q,
                "empty",
                Pack({"scope": pack.scope, "documents": []}),
                {**meta, "source": None, "version": None, "evidence": None},
            )
            break
    if any(counts[m, k] != n for m in range(len(markers)) for k, n in limits.items()):
        raise ValueError("Missing an affected, unaffected or unsupported call")


def summarize(run, paths):
    slots = {
        q["id"]: {
            "site": SERVICES[q["site"]],
            "day": DAYS[q["day"]],
            "field": FIELDS[q["field"]],
        }
        for q in questions("development")
    }
    result = audit(
        run,
        paths,
        folder_name=PANEL,
        expected_counts={"changed": 12, "retained": 6, "missing": 6},
    )
    for name, record in result.items():
        record["weights"] = file_hash(paths[name])
        outcomes = Counter()
        for line in (run / name / PANEL / "traces.jsonl").read_text().splitlines():
            row = json.loads(line)
            if row["expected"]["evidence"] is None:
                continue
            decision = row["result"]
            if row["spoken_correct"]:
                outcome = "correct_transcript"
            elif any(v != decision.get(k) for k, v in slots[row["question"]].items()):
                outcome = "request_slots"
            elif not row["source_correct"]:
                outcome = "retrieval"
            elif decision.get("evidence") is None:
                outcome = "reader_returned_null"
            elif not row["span_correct"]:
                outcome = "reader_selected_different_span"
            elif not row["content_correct"]:
                outcome = "response_text"
            else:
                outcome = "waveform_transcript"
            outcomes[outcome] += 1
        if outcomes.total() != 72:
            raise ValueError(
                "Expected 18 supported calls across four handbook conditions"
            )
        record["supported_spoken_outcomes"] = dict(outcomes)
    write_json(
        ROOT / "results/local-rule-revision.json",
        {"design": file_hash(DESIGN), "runs": result},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("arm")
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    names = read(DESIGN)["arms"]
    weights = endpoints(a.run)
    weights["edition-margin"] = a.run / "edition-margin/reader.pt"
    paths = {n: weights[n] for n in names}
    if a.arm == "summary":
        summarize(a.run, paths)
    else:
        replay(a.run, a.arm, a.device, weight=paths[a.arm], panel=PANEL, recordings=24)
