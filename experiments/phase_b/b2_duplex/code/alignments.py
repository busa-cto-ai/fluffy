"""Check the listener on the same correction starting at four offsets of the Mimi tick."""

import argparse
import json
import wave
from collections import deque
from pathlib import Path

import numpy as np
import torch

from src.admission import Admission, file_hash
from src.codec import FRAME, RATE, MimiCodec

from .listener import LABELS, QUIET_TICKS, RMS_GATE, Listener, features


def score(data, paths, out, device):
    rows = list(map(json.loads, (data / "manifest.jsonl").read_text().splitlines()))
    admission = Admission()
    tracks = []
    for row in rows:
        admission.source(data, row, {"input"}, {"test"})
        with wave.open(str(data / row["wav"])) as wav:
            pcm = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2")
        idx = np.flatnonzero(abs(pcm.astype(np.int32)) > 128)
        tracks.append(pcm[max(0, idx[0] - 480) : idx[-1] + 481])
    codec = MimiCodec(device)
    models = []
    for path in paths:
        bundle = torch.load(path, map_location="cpu", weights_only=True)
        model = Listener(bundle["inputs"]).eval().to(device)
        model.load_state_dict(bundle["weights"])
        models.append(model)
    cases = []
    with torch.inference_mode():
        for i, (row, track) in enumerate(zip(rows, tracks, strict=True)):
            waves = [
                np.concatenate(
                    [
                        np.zeros(RATE // 2 + shift),
                        tracks[0],
                        np.zeros(round(1.15 * RATE)),
                        track,
                        np.zeros(RATE // 2 + FRAME - shift),
                    ]
                )
                for shift in range(0, FRAME, FRAME // 4)
            ]
            x = (
                torch.tensor(np.array(waves), device=device, dtype=torch.float32)
                / 32768
            )
            x = torch.nn.functional.pad(x, (0, (-x.shape[1]) % FRAME))
            pre = [deque(maxlen=2) for _ in waves]
            turns = [[] for _ in waves]
            quiet = [0] * len(waves)
            labels = [[[] for _ in waves] for _ in models]
            with codec.model.streaming(len(waves)):
                for step in x.split(FRAME, dim=1):
                    z = features(codec, codec.model.encode(step[:, None]))[:, 0]
                    voiced = (step.square().mean(1).sqrt() >= RMS_GATE).tolist()
                    for j, v in enumerate(voiced):
                        if v and not turns[j]:
                            turns[j].extend(pre[j])
                        if v or turns[j]:
                            turns[j].append(z[j])
                            quiet[j] = 0 if v else quiet[j] + 1
                            if quiet[j] == QUIET_TICKS:
                                seq = torch.stack(turns[j])[None]
                                for model, arm in zip(models, labels, strict=True):
                                    probs = model(
                                        seq, torch.tensor([seq.shape[1]], device=device)
                                    ).softmax(1)[0]
                                    arm[j].append(
                                        LABELS[int(probs.argmax())]
                                        if float(probs.max()) >= 0.65
                                        else "other"
                                    )
                                turns[j].clear()
                                quiet[j] = 0
                        pre[j].append(z[j])
            cases.append(
                {
                    "id": row["session_id"],
                    "expected": [rows[0]["target"], row["target"]],
                    "arms": labels,
                }
            )
    result = {
        "checkpoints": [file_hash(p) for p in paths],
        "offset_samples": list(range(0, FRAME, FRAME // 4)),
        "cases": cases,
        "correct": [
            sum(sequence == c["expected"] for c in cases for sequence in c["arms"][k])
            for k in range(len(models))
        ],
        "total": 4 * len(cases),
    }
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(result["correct"], result["total"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("checkpoints", type=Path, nargs="+")
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    score(a.data, a.checkpoints, a.out, a.device)
