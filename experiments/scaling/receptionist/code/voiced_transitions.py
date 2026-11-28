"""Compare decoded voicing at the same time in reference-timed acoustic renders."""

import torch
from torch.nn import functional as F

from src.admission import file_hash

from .listener_review import read
from .paired_voice import lag_features
from .voice import read_pcm


def onset_windows(voiced):
    """First 60 ms after two unvoiced and three consecutive voiced analysis windows."""
    v = F.pad(voiced.to(torch.bool), (2, 2))
    first = ~v[:-4] & ~v[1:-3] & v[2:-2] & v[3:-1] & v[4:]
    first[:2] = False
    following = F.pad(first.float(), (5, 0)).unfold(0, 6, 1).amax(-1).bool()
    return first, voiced & following


def signal(path, digest):
    if file_hash(path) != digest:
        raise ValueError(
            "Audio differs from the waveform assessed for words and spectrum"
        )
    return torch.from_numpy(read_pcm(path).astype("float32")).div_(32768)


@torch.inference_mode()
def compare(control, folders):
    reference = read(control / "report.json")
    tables = {}
    for name, folder in folders.items():
        table = read(folder / "report.json")
        if any(
            table[k] != reference[k]
            for k in ("codec_sha256", "references_sha256", "split")
        ):
            raise ValueError("Expected matched acoustic controls")
        if [r["text"] for r in table["rows"]] != [r["text"] for r in reference["rows"]]:
            raise ValueError("Transfer sentences differ")
        tables[name] = table
    errors = {name: {"onsets": [], "all_voiced": []} for name in folders}
    lost = {name: {"onsets": 0, "all_voiced": 0} for name in folders}
    counts = {"onsets": 0, "all_voiced": 0}
    events = 0
    for i, row in enumerate(reference["rows"]):
        wav = row["wav"]
        ref = signal(control / ("codec-" + wav), row["modes"]["codec"]["sha256"])
        pitch, voiced = lag_features(ref[None])
        start, onsets = onset_windows(voiced[0])
        events += int(start.sum())
        masks = {"onsets": onsets, "all_voiced": voiced[0]}
        for key, mask in masks.items():
            counts[key] += int(mask.sum())
        for name, folder in folders.items():
            record = tables[name]["rows"][i]
            audio = signal(
                folder / ("candidate_teacher_timing-" + wav),
                record["modes"]["candidate_teacher_timing"]["sha256"],
            )
            audio = F.pad(audio, (0, max(0, len(ref) - len(audio))))[: len(ref)]
            heard, regular = lag_features(audio[None])
            for key, mask in masks.items():
                lost[name][key] += int((mask & ~regular[0]).sum())
                joint = mask & regular[0]
                errors[name][key].append((heard[0, joint] - pitch[0, joint]).abs())
    if not all(counts.values()):
        raise ValueError("No qualifying voiced windows")
    scores = {}
    for name in folders:
        scores[name] = {}
        for key, count in counts.items():
            err = torch.cat(errors[name][key])
            scores[name][key] = {
                "reference_windows": count,
                "candidate_missing_voicing": lost[name][key],
                "joint_voiced": len(err),
                "median_absolute_pitch_error_semitones": float(torch.quantile(err, 0.5))
                if len(err)
                else None,
            }
    return {
        "scope": "Teacher phone durations. Reference and candidate windows compared at the same decoded sample. Autocorrelation uses 40 ms windows at a 10 ms hop. Windows overlap. A voiced onset follows at least two unvoiced windows and begins at least three consecutive voiced windows. This is an acoustic diagnostic. Human texture preference requires listening.",
        "reference_manifest": reference["references_sha256"],
        "utterances": len(reference["rows"]),
        "onset_events": events,
        "scores": scores,
    }
