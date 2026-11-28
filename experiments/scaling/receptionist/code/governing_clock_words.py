"""Audit ASR spellings of a short minute with an explicit hour and meridiem."""

import argparse
import re
from pathlib import Path

from src.admission import file_hash

from .carrier_errors import value_words
from .corpus import ROOT, write_json
from .hours_data import HUMAN
from .listener_review import read
from .voice_text import UNKNOWN

# "6 o 5 p.m." and "6:05 p.m." denote the same time. Require the full time
# expression so the normalization cannot change an isolated number or room ID.
SHORT_MINUTE = re.compile(
    r"\b(1[0-2]|[1-9])\s+o\s+([1-9])(?=\s*[ap]\.?\s*m\b)", re.IGNORECASE
)


def normalize_clock(text):
    return SHORT_MINUTE.sub(r"\1:0\2", text)


def audit(run):
    out = {}
    matched = {}
    for arm in ("previous", "latent", "supervised", "augmented"):
        root = run / "spoken" / arm
        folder = root / "human"
        if not (ROOT / f"results/governing-rule-spoken-{arm}.json").exists():
            raise ValueError("Incomplete spoken evaluation")
        signature = {}
        paired = {"strict_abstention": 0, "permitted_fact": 0, "both": 0}
        for panel in ("human", "weekdays"):
            for path in (root / panel).glob("*.json"):
                if path.name == "provenance.json":
                    continue
                trials = read(path)
                for t in trials:
                    key = (t["id"], t["layout"], t["edit"])
                    if (
                        key in signature
                        or file_hash(path.parent / t["wav"]) != t["sha256"]
                    ):
                        raise ValueError(f"Duplicate trial or changed waveform: {key}")
                    signature[key] = (
                        t["input_sha256"],
                        t["gold"],
                        t["body_sha256"],
                        tuple(
                            t["trace"].get(k)
                            for k in (
                                "query",
                                "source",
                                "version",
                                "site",
                                "day",
                                "field",
                            )
                        ),
                    )
                if panel == "weekdays":
                    deletion, inherit = (
                        next(t for t in trials if (t["layout"], t["edit"]) == key)
                        for key in (("inline", "deleted"), ("inheritance", "inherit"))
                    )
                    if deletion["input_sha256"] != inherit["input_sha256"] or (
                        deletion["gold"]["source"] != inherit["gold"]["source"]
                        or deletion["gold"]["version"] == inherit["gold"]["version"]
                    ):
                        raise ValueError("Unmatched instruction intervention")
                    d, i = deletion["audible"], inherit["audible"]
                    paired["strict_abstention"] += d
                    paired["permitted_fact"] += i
                    paired["both"] += d and i
        if len(signature) != 364 or (matched and signature != matched):
            raise ValueError(
                f"Unmatched callers, handbooks or upstream choices for {arm}"
            )
        matched = signature
        changes = []
        strict = set()
        normalized = set()
        for caller in read(HUMAN)["rows"]:
            rows = read(folder / (caller["id"] + ".json"))
            pair = [t for t in rows if t["edit"] in ("original", "revised")]
            if len(pair) != 2:
                raise ValueError("Missing an edition")
            successes = []
            for t in pair:
                wanted = t["gold"]["text"]
                if wanted == UNKNOWN:
                    raise ValueError("Expected two written times")
                heard = normalize_clock(t["heard"])
                correct = value_words(heard) == value_words(wanted)
                successes.append(t["span"] and correct)
                if correct != t["audible"]:
                    changes.append(
                        {
                            "id": t["id"],
                            "edit": t["edit"],
                            "heard": t["heard"],
                            "normalized": heard,
                            "expected": wanted,
                            "sha256": t["sha256"],
                        }
                    )
            if all(t["span"] and t["audible"] for t in pair):
                strict.add(caller["id"])
            if all(successes):
                normalized.add(caller["id"])
        out[arm] = {
            "callers": len(read(HUMAN)["rows"]),
            "strict_both_editions": len(strict),
            "clock_normalized_both_editions": len(normalized),
            "changes": changes,
            "matched_waveforms": len(signature),
            "instruction_pair_spoken": paired,
        }
    write_json(ROOT / "results/governing-rule-clock-words.json", out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    audit(p.parse_args().run)
