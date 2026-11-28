"""Build an admitted single-speaker corpus for factual values in longer utterances."""

import argparse
import json
import random
import wave
from collections import Counter

from src.admission import file_hash

from .admission import verify_rows
from .clause_data import FOLDER, render
from .corpus import FIELDS, ROOT, WORK, inventory, write_json
from .short_fact_voice import INDEX
from .teacher import phone_ids
from .voice_text import reply

DESIGN = ROOT / "data/voice-phrase-coverage.json"
SPLITS = ("train-phrase-coverage", "development-phrase-coverage")


def scripts():
    cfg = json.loads(DESIGN.read_text())
    lexicon = json.loads((WORK / FOLDER / "lexicon.json").read_text())
    used = {
        json.loads(line)["text"].casefold()
        for path in INDEX.glob("*.jsonl")
        if path.stem not in {*SPLITS, "test"}
        for line in path.read_text().splitlines()
    }
    forms = set()
    result = {}
    for split in SPLITS:
        spec = cfg[split]
        rng = random.Random(f"{cfg['seed']}/{split}")
        rows = {}
        for field, name in enumerate(FIELDS):
            pool = inventory(spec["partition"], name)
            for form in spec[name]:
                if form.count("{}") != 1 or form.casefold() in forms:
                    raise ValueError("Repeated or ambiguous wording")
                forms.add(form.casefold())
                count = spec["values_per_form"]
                if field == 2:
                    values = rng.sample(pool, count)
                else:
                    values = [
                        v
                        for morning in (True, False)
                        for v in rng.sample(
                            [v for v in pool if (int(v[:2]) < 12) == morning],
                            count // 2,
                        )
                    ]
                for value in values:
                    literal = reply(field, value).removeprefix(
                        ("We open at ", "We close at ", "Please use room ")[field]
                    )
                    if field == 2:
                        literal = literal.removesuffix(".")
                    text = form.format(literal)
                    if text.casefold() in used:
                        raise ValueError(f"Repeated recording script: {text}")
                    used.add(text.casefold())
                    phone_ids(text, lexicon)
                    rows[text] = {
                        "field": name,
                        "value": value,
                        "form": form,
                        "continued": bool(form.split("{}")[1].strip(".")),
                    }
        result[split] = rows
    return result


def verify(groups):
    report = {}
    for split, phrases in groups.items():
        root = WORK / FOLDER / split
        manifest = json.loads((root / "manifest.json").read_text())
        verify_rows(split, "target_voice", manifest, speech_folder=FOLDER)
        if {r["text"] for r in manifest} != phrases.keys():
            raise ValueError("Waveform and training inventories differ")
        count = Counter()
        seconds = 0
        for row in manifest:
            details = phrases[row["text"]]
            count[details["field"]] += 1
            with wave.open(str(root / row["wav"])) as wav:
                if (
                    row["voice"],
                    wav.getframerate(),
                    wav.getnchannels(),
                    wav.getsampwidth(),
                ) != ("af_heart", 24000, 1, 2):
                    raise ValueError("Unexpected speaker or audio format")
                n = wav.getnframes()
                if n != sum(row["durations"]) * 600 + 12000 or len(
                    row["durations"]
                ) != len(row["phones"]):
                    raise ValueError("Incomplete aligned sentence")
                wav.setpos(n - 12000)
                if wav.readframes(12000) != bytes(24000):
                    raise ValueError("The terminal half second must be silent")
                seconds += n / 24000
        report[split] = {
            "utterances": len(manifest),
            "fields": dict(count),
            "continued_after_value": sum(r["continued"] for r in phrases.values()),
            "seconds_including_silence": round(seconds, 2),
            "admitted_index": file_hash(INDEX / (split + ".jsonl")),
            "local_manifest": file_hash(root / "manifest.json"),
        }
    write_json(
        ROOT / "results/voice-phrase-coverage-data.json",
        {"design": file_hash(DESIGN), "speaker": "af_heart", "splits": report},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    groups = scripts()
    render(args.workers, inventories={k: sorted(v) for k, v in groups.items()})
    verify(groups)
