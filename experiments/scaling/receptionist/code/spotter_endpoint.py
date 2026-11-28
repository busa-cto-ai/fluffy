"""Measure premature responses and endpoint delay on matched, complete call waveforms."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

import numpy as np

from experiments.phase_b.b2_duplex.code.listener import QUIET_TICKS, RMS_GATE
from experiments.phase_b.b2_duplex.code.session import AUDIBLE
from src.admission import file_hash
from src.codec import FRAME

from .carrier_errors import value_words
from .corpus import ROOT, WORK, write_json
from .listener_review import read
from .voice import read_pcm
from .weekday_speakers import SPLITS


def measure(run):
    result = {}
    caller_dir = WORK / "callers" / SPLITS["position"]
    boundaries = {}
    for row in read(caller_dir / "manifest.json"):
        pcm = read_pcm(caller_dir / row["wav"])
        if file_hash(caller_dir / row["wav"]) != row["sha256"]:
            raise ValueError("Changed caller audio")
        frames = (
            np.pad(pcm, (0, -len(pcm) % FRAME)).reshape(-1, FRAME).astype(np.float64)
        )
        active = np.flatnonzero(np.sqrt(np.square(frames).mean(1)) / 32768 >= RMS_GATE)
        boundaries[row["sha256"]] = {
            quiet: [
                int(s[-1]) + quiet
                for s in np.split(active, np.flatnonzero(np.diff(active) > quiet) + 1)
            ]
            for quiet in (QUIET_TICKS, QUIET_TICKS + 2)
        }
    for arm in ("parent", "utterance"):
        conditions = []
        for suffix in ("", "-grace2"):
            base = run / (arm + suffix) / "weekday-position"
            table = {}
            for line in (base / "traces.jsonl").read_text().splitlines():
                row = json.loads(line)
                key = (row["question"], row["condition"])
                if key in table:
                    raise ValueError("Duplicate reply")
                table[key] = row
            conditions.append((base, table))
        (before_root, before), (after_root, after) = conditions
        if before.keys() != after.keys() or len(before) != 270:
            raise ValueError("Endpoint panels differ")
        if (
            read(before_root / "report.json")["weights"]
            != read(after_root / "report.json")["weights"]
        ):
            raise ValueError("Endpoint comparison changed model weights")
        stats = defaultdict(Counter)
        final_delay = defaultdict(list)
        paired_values = defaultdict(dict)
        premature = Counter()
        for (qid, edition), original in before.items():
            new = after[qid, edition]
            if any(
                new[k] != original[k]
                for k in ("input_sha256", "expected", "expected_utterance")
            ):
                raise ValueError("Question or handbook changed")
            a = [e for e in original["events"] if e["kind"] == "lookup"]
            b = [e for e in new["events"] if e["kind"] == "lookup"]
            split = len(a) > 1
            cohort = "previously_split" if split else "single_turn_control"
            expected = boundaries[original["input_sha256"]]
            if [e["tick"] for e in a] != expected[QUIET_TICKS] or [
                e["tick"] for e in b
            ] != expected[QUIET_TICKS + 2]:
                raise ValueError(
                    "Actual lookup ticks differ from the acoustic endpoint"
                )
            final_delay[cohort].append(b[-1]["tick"] - a[-1]["tick"])
            if edition == "original":
                m = stats[cohort]
                m["recordings"] += 1
                m["single_after_grace"] += len(b) == 1
                if split:
                    onset = [e for e in original["events"] if e["kind"] == "onset"][1]
                    grounded = next(
                        e for e in original["events"] if e["kind"] == "grounded"
                    )
                    pcm = read_pcm(before_root / original["wav"]).astype(np.int32)
                    early = pcm[grounded["tick"] * FRAME : onset["sample"]]
                    premature["first_handbook_calls"] += 1
                    premature["generated_before_resumed_speech"] += (
                        grounded["tick"] < onset["tick"]
                    )
                    premature["audible_before_resumed_speech"] += bool(
                        len(early) and (np.abs(early) > AUDIBLE).any()
                    )
            if edition in ("original", "revised"):
                for label, row in (("before", original), ("after", new)):
                    paired_values[qid][label, edition] = value_words(
                        row["transcript"]
                    ) == value_words(row["expected_utterance"])
                if (
                    not split
                    and original["scored_pcm_sha256"] != new["scored_pcm_sha256"]
                ):
                    stats[cohort]["changed_scored_waveforms"] += 1
        for qid, outcomes in paired_values.items():
            split = (
                sum(e["kind"] == "lookup" for e in before[qid, "original"]["events"])
                > 1
            )
            m = stats["previously_split" if split else "single_turn_control"]
            good_before, good_after = (
                all(outcomes[key, c] for c in ("original", "revised"))
                for key in ("before", "after")
            )
            m["both_values_before"] += good_before
            m["both_values_after"] += good_after
            m["gained"] += good_after and not good_before
            m["lost"] += good_before and not good_after
        result[arm] = {
            "cohorts": dict(stats),
            "premature_playout": dict(premature),
            "last_lookup_delay_ticks": {
                k: {"minimum": min(v), "median": median(v), "maximum": max(v)}
                for k, v in final_delay.items()
            },
            "trace_hashes": [
                file_hash(p / "traces.jsonl") for p in (before_root, after_root)
            ],
        }
    write_json(ROOT / "results/weekday-endpoint-impact.json", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    measure(p.parse_args().run)
