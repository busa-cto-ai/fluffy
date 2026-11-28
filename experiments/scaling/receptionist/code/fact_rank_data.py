"""Matched fictional handbooks with the two editions blocked or interleaved by rule."""

import random
import re
from pathlib import Path

import torch

from src.admission import file_hash

from .corpus import ROOT, SERVICES, partition, schedule
from .evidence import TextWorker, label_bank
from .listener_review import read
from .passage_context import VALUE, status_pair
from .reasoning_data import BASE

DESIGN = ROOT / "data/fact-ranking.json"


def interleave(episode, body, keys, obsolete):
    sentences = list(re.finditer(r"\S.*?[.!?](?=\s|$)", body))
    if " ".join(m[0] for m in sentences) != body:
        raise ValueError("The layout control requires complete sentences")
    count = len(obsolete)
    prefix = len(sentences) - 2 * count
    if prefix < 0 or not count:
        raise ValueError("Expected two parallel editions")
    order = list(range(prefix))
    rng = random.Random(f"fact-layout/{episode}")
    for i in range(count):
        pair = [prefix + i, prefix + i + count]
        if rng.getrandbits(1):
            pair.reverse()
        order.extend(pair)
    new = " ".join(sentences[i][0] for i in order)
    cursor = 0
    shifts = {}
    stale = []
    for i in order:
        m = sentences[i]
        shifts[i] = cursor - m.start()
        if any(a <= m.start() < b for a, b in obsolete):
            stale.append((cursor, cursor + len(m[0])))
        cursor += len(m[0]) + 1
    mapped = {}
    for slot, key in keys.items():
        if key is None:
            mapped[slot] = None
            continue
        a, b = key["span"]
        shift = next(
            shifts[i] for i, m in enumerate(sentences) if m.start() <= a < b <= m.end()
        )
        a, b = a + shift, b + shift
        if new[a:b] != key["value"]:
            raise ValueError("Reordering changed the fact")
        mapped[slot] = {**key, "span": [a, b]}
    if len(stale) != count:
        raise ValueError("Reordering changed edition status")
    return new, mapped, stale


def passages(part, layout):
    spec = read(DESIGN)[part]
    split = "development" if part == "fresh" else "train"
    for i in range(spec["episodes"]):
        ep = spec["start"] + i
        cycle, group = divmod(i, len(spec["markers"]))
        site = (cycle + group) % len(SERVICES)
        markers = spec["markers"][group]
        body, gold = schedule(
            split, ep, 1, site, omit_exception_field=bool(cycle // 2 % 2)
        )
        arms = status_pair(
            split, ep, body, gold, markers=markers, suffix=bool(cycle % 2)
        )
        for revision, (text, answers, stale) in enumerate(arms):
            if layout == "interleaved":
                text, answers, stale = interleave(ep, text, answers, stale)
            if any(partition(v) != split for v in VALUE.findall(text)):
                raise ValueError("Fact inventory crossed splits")
            yield ep, revision, group, site, text, answers, stale


def load_bank(run, part, layout, device):
    path = run / f"{part}-{layout}.pt"
    provenance = {
        "design": file_hash(DESIGN),
        "part": part,
        "layout": layout,
        "generator": file_hash(Path(__file__)),
        "schedule": file_hash(ROOT / "code/corpus.py"),
        "status": file_hash(ROOT / "code/passage_context.py"),
        "encoder": file_hash(BASE / "modernbert/model.safetensors"),
        "tokenizer": file_hash(BASE / "modernbert/tokenizer.json"),
    }
    if path.exists():
        saved = torch.load(path, weights_only=True)
        if saved["provenance"] != provenance:
            raise ValueError("Data recipe or encoder changed")
        return saved["rows"]
    worker = TextWorker("modern", device, directory=BASE / "modernbert")
    rows = []
    for ep, rev, group, site, body, answers, stale in passages(part, layout):
        x, g, offsets = worker.encode(
            body, title=f"{SERVICES[site].capitalize()} visitor schedule"
        )
        row = label_bank(body, answers, x, g, offsets)
        starts = [a for j, (a, _) in enumerate(offsets) if j == 0 or g[j] != g[j - 1]]
        row.update(
            episode=ep,
            revision=rev,
            family="revision",
            marker_group=group,
            stale=torch.tensor([any(a <= s < b for a, b in stale) for s in starts]),
        )
        rows.append(row)
    tmp = path.with_suffix(".tmp")
    torch.save({"provenance": provenance, "rows": rows}, tmp)
    tmp.replace(path)
    return rows
