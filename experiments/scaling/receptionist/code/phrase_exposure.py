"""Replace one training sentence with another expression of the identical factual literal."""

from collections import defaultdict
import random

from src.admission import file_hash

from .acoustic_code_fit import targets
from .clause_data import FOLDER
from .corpus import FIELDS, ROOT, WORK
from .teacher import phone_ids
from .voice_phrase_coverage import DESIGN, scripts
from .voice_text import reply

FIT = ROOT / "data/voice-phrase-fit.json"
SPLIT = "train-phrase-coverage"


def literal_boundaries(text, details, lexicon):
    before, after = details["form"].split("{}")
    field = FIELDS.index(details["field"])
    spelled = reply(field, details["value"]).removeprefix(
        ("We open at ", "We close at ", "Please use room ")[field]
    )
    if field == 2:
        spelled = spelled.removesuffix(".")
    if before + spelled + after != text:
        raise ValueError("Cannot align the factual value to this utterance")
    # Exclude the end-of-sequence sentinel when taking the two prefix lengths.
    first = len(phone_ids(before, lexicon)) - 1
    end = len(phone_ids(before + spelled, lexicon)) - 1
    return first, end


def pool(original, lexicon):
    descriptors = scripts()[SPLIT]
    data, manifests = targets((SPLIT,))
    groups = defaultdict(list)
    for r in data[SPLIT]:
        details = descriptors[r["text"]]
        a, b = literal_boundaries(r["text"], details, lexicon)
        if r["phones"].tolist() != phone_ids(
            r["text"], lexicon
        ) or not 0 < a < b <= len(r["durations"]):
            raise ValueError("Factual range exceeds the teacher-aligned phone sequence")
        r["value_start"] = int(r["durations"][:a].sum()) * 600
        r["value_end"] = int(r["durations"][:b].sum()) * 600
        groups[details["field"], details["value"]].append(r)
    available = {
        text: groups.get((field, value), [])
        for text, (field, value, _, _) in original.items()
    }
    reachable = {r["text"] for rows in available.values() for r in rows}
    info = {
        "corpus": file_hash(DESIGN),
        "protocol": file_hash(FIT),
        "match_code": file_hash(ROOT / "code/phrase_exposure.py"),
        "manifest": manifests[SPLIT],
        "bank": file_hash(WORK / FOLDER / SPLIT / "codec.pt"),
        "reachable_new_lines": len(reachable),
        "total_new_lines": len(descriptors),
        "original_lines_with_a_match": sum(bool(v) for v in available.values()),
        "original_lines": len(available),
    }
    return available, info


def replace(rows, matches, step, seed):
    index = 4 + int(step % 2 == 0)
    alternatives = matches[rows[index]["text"]]
    if alternatives:
        rows[index] = random.Random(f"phrase-coverage/{seed}/{step}").choice(
            alternatives
        )
        return rows[index]["text"]
    return None
