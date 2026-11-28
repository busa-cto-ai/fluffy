"""Count observed internal silences and annotated caller boundaries at two endpoint deadlines."""

import re
import subprocess
from itertools import pairwise
from statistics import median

import numpy as np

from src.admission import file_hash
from src.codec import FRAME, RATE

from .completion_training import voiced_frames
from .corpus import ROOT, WORK, write_json
from .hours_data import HUMAN
from .listener_review import read
from .telephone_eval import FRESH


def words(turn):
    return re.findall(
        r"[a-z]+", re.sub(r"\[[^\]]*\]", "", turn["human_transcript"].lower())
    )


def measure():
    root = WORK / "human-fields"
    pauses = []
    turns = 0
    for manifest in (HUMAN, FRESH):
        for row in read(manifest)["rows"]:
            key = row["id"]
            source = root / "source" / (key + ".wav")
            transcript = root / "harper/data/transcript" / (key + ".json")
            if (file_hash(source), file_hash(transcript)) != (
                row["source_sha256"],
                row["transcript_sha256"],
            ):
                raise ValueError("Source telephone audio or annotation differs")
            dialogue = read(transcript)
            callers = sorted(
                (t for t in dialogue if t["speaker_role"] == "caller"),
                key=lambda t: t["start_ms"],
            )
            agents = [t for t in dialogue if t["speaker_role"] == "agent" and words(t)]
            pcm = subprocess.check_output(
                [
                    "ffmpeg",
                    "-loglevel",
                    "error",
                    "-i",
                    str(source),
                    "-ar",
                    str(RATE),
                    "-f",
                    "s16le",
                    "-",
                ]
            )
            samples = np.frombuffer(pcm, dtype="<i2")
            frames = samples[: len(samples) // FRAME * FRAME].reshape(-1, FRAME)
            active = voiced_frames(frames)
            start = np.array([t["start_ms"] for t in callers])
            stop = start + np.array([t["duration_ms"] for t in callers])
            for a, b in pairwise(active):
                gap = int(b - a - 1) * 80
                if gap < 320:
                    continue
                left, right = (int(a) * 80 + 40, int(b) * 80 + 40)
                ix = np.flatnonzero((start <= left) & (left < stop))
                iy = np.flatnonzero((start <= right) & (right < stop))
                if len(ix) != 1 or len(iy) != 1:
                    continue
                i, j = int(ix[0]), int(iy[0])
                if i == j and callers[i]["index"] == row["segment_index"]:
                    kind = "within-hours-request"
                elif (
                    j == i + 1
                    and words(callers[i])
                    and words(callers[j])
                    and stop[i] - left <= 240
                    and right - start[j] <= 240
                    and any(
                        stop[i] <= t["start_ms"]
                        and t["start_ms"] + t["duration_ms"] <= start[j]
                        for t in agents
                    )
                ):
                    kind = "between-caller-turns-with-agent-reply"
                else:
                    continue
                pauses.append(
                    {
                        "call": key,
                        "last_active_center_ms": left,
                        "quiet_ms": gap,
                        "kind": kind,
                    }
                )
            turns += 1
    counts = {}
    for kind in ("within-hours-request", "between-caller-turns-with-agent-reply"):
        rows = [r for r in pauses if r["kind"] == kind]
        gaps = [r["quiet_ms"] for r in rows]
        counts[kind] = {
            "gaps": len(gaps),
            "calls": len({r["call"] for r in rows}),
            "median_gap_ms": median(gaps) if gaps else None,
            "commit_by_480": sum(g >= 480 for g in gaps),
            "commit_by_960": sum(g >= 960 for g in gaps),
        }
    write_json(
        ROOT / "results/recorded-fields-native-pauses.json",
        {
            "input_calls": turns,
            "manifests": [file_hash(p) for p in (HUMAN, FRESH)],
            "minimum_quiet_ms": 320,
            "endpoint_match_tolerance_ms": 240,
            "counts": counts,
            "matched": pauses,
        },
    )


if __name__ == "__main__":
    measure()
