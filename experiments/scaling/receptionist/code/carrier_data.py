"""Render independent single-voice phrasings for factual times and room numbers."""

import argparse
import json
import random

from .clause_data import FOLDER, render
from .corpus import FIELDS, ROOT, WORK, inventory, partition
from .short_fact_voice import INDEX
from .short_fact_voice import scripts as calibration_scripts
from .teacher import phone_ids, vocabulary
from .voice_text import reply

DESIGN = ROOT / "data/carrier-voice.json"


PAIRED = ROOT / "data/paired-carrier.json"
TRANSFER = "development-paired-carriers"


DEPTH = ROOT / "data/depth-voice.json"
DEPTH_TRANSFER = "development-depth-carriers"


LOSS_BALANCE = ROOT / "data/voice-loss-balance.json"
LOSS_TRANSFER = "development-loss-carriers"


def inventories(*, paired=False, depth=False, loss_balance=False):
    cfg = json.loads(DESIGN.read_text())
    lexicon = json.loads((WORK / FOLDER / "lexicon.json").read_text())
    known = set(calibration_scripts())
    for split in (
        "train",
        "train-rich",
        "train-clauses",
        "train-intonation",
        "calibration-clauses",
        "calibration-intonation",
        "development",
    ):
        known.update(
            json.loads(line)["text"]
            for line in (INDEX / f"{split}.jsonl").read_text().splitlines()
        )
    groups = json.loads((ROOT / "data/short-fact-voice.json").read_text())["forms"]
    forms = {form for group in groups for form in group}
    inventories = {}
    splits = ["train-carriers", "development-carriers"]
    if paired or depth or loss_balance:
        cfg[TRANSFER] = json.loads(PAIRED.read_text())["transfer"]
        splits.append(TRANSFER)
    if depth or loss_balance:
        cfg[DEPTH_TRANSFER] = json.loads(DEPTH.read_text())["transfer"]
        splits.append(DEPTH_TRANSFER)
    if loss_balance:
        cfg[LOSS_TRANSFER] = json.loads(LOSS_BALANCE.read_text())["transfer"]
        splits.append(LOSS_TRANSFER)
    for split in splits:
        recipe = cfg[split]
        rng = random.Random(f"{cfg['seed']}/{split}")
        rows = {}
        for field, name in enumerate(FIELDS):
            values = inventory(recipe["partition"], name)
            for form in recipe[name]:
                if form in forms or not form.endswith("{}") or form.count("{}") != 1:
                    raise ValueError(f"Repeated or invalid carrier form: {form}")
                forms.add(form)
                prefix = form[:-2].rstrip()
                if set(vocabulary(prefix)) - lexicon.keys():
                    raise ValueError(
                        f"Carrier exceeds the admitted pronunciation inventory: {prefix}"
                    )
                boundary = len(phone_ids(prefix, lexicon)) - 1
                count = recipe["per_form"]
                pools = (
                    [values]
                    if field == 2
                    else [
                        [v for v in values if (int(v[:2]) < 12) == morning]
                        for morning in (True, False)
                    ]
                )
                # The limited development inventory may repeat a value across forms.
                for pool in pools:
                    choices = []
                    for value in pool:
                        spelled = reply(field, value).removeprefix(
                            ("We open at ", "We close at ", "Please use room ")[field]
                        )
                        text = form.format(spelled)
                        if text not in known:
                            choices.append((text, value, spelled))
                    for text, value, spelled in rng.sample(
                        choices, count // len(pools)
                    ):
                        if partition(value) != recipe["partition"] or text in rows:
                            raise ValueError(
                                "Repeated script or factual value crossed partitions"
                            )
                        rows[text] = (name, value, spelled, boundary)
        known.update(rows)
        inventories[split] = rows
    return inventories


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=4)
    panel = p.add_mutually_exclusive_group()
    panel.add_argument("--paired-transfer", action="store_true")
    panel.add_argument("--depth-transfer", action="store_true")
    panel.add_argument("--loss-transfer", action="store_true")
    a = p.parse_args()
    groups = inventories(
        paired=a.paired_transfer, depth=a.depth_transfer, loss_balance=a.loss_transfer
    )
    if a.loss_transfer:
        groups = {LOSS_TRANSFER: groups[LOSS_TRANSFER]}
    if a.depth_transfer:
        groups = {DEPTH_TRANSFER: groups[DEPTH_TRANSFER]}
    if a.paired_transfer:
        groups = {TRANSFER: groups[TRANSFER]}
    render(a.workers, inventories={k: sorted(v) for k, v in groups.items()})
