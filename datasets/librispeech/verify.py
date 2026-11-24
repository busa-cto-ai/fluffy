"""Check locked source metadata, split independence and every materialized WAV."""

import hashlib
import json
import wave
from pathlib import Path

HERE = Path(__file__).resolve().parent


def verify():
    summary = json.loads((HERE / "summary.json").read_text())
    seen = {}
    for split, expected in summary.items():
        path = HERE / f"{split}.jsonl"
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected["manifest_sha256"]:
            raise ValueError(f"Manifest digest mismatch for {split}")
        fields = {
            key: set()
            for key in (
                "session_id",
                "group",
                "book",
                "project",
                "pcm16_sha256",
                "transcript",
            )
        }
        frames = 0
        with path.open() as manifest:
            for line in manifest:
                row = json.loads(line)
                for key, values in fields.items():
                    if row[key] in seen.get(key, ()):
                        raise ValueError(f"Cross-split {key}: {row['session_id']}")
                    if key in ("session_id", "pcm16_sha256") and row[key] in values:
                        raise ValueError(f"Repeated {key} in {split}")
                    values.add(row[key])
                with wave.open(str(HERE / row["wav"]), "rb") as wav:
                    n = wav.getnframes()
                    if (
                        wav.getparams()[:3] != (1, 2, 24000)
                        or abs(n - 1.5 * row["samples_16k"]) > 1
                    ):
                        raise ValueError(
                            f"Unexpected PCM format or length for {row['session_id']}"
                        )
                    wav.setpos(n - 1)
                    if len(wav.readframes(1)) != 2:
                        raise ValueError(f"Truncated WAV for {row['session_id']}")
                frames += n
        if len(fields["session_id"]) != expected["clips"]:
            raise ValueError(f"Incorrect {split} count")
        for key, values in fields.items():
            seen.setdefault(key, set()).update(values)
        print(
            f"{split}: {expected['clips']} WAVs, {len(fields['group'])} readers, {frames / 24000 / 3600:.3f} h"
        )


if __name__ == "__main__":
    verify()
