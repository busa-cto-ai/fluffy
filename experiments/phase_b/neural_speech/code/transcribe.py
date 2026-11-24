"""Blind waveform check. Send only this experiment's synthetic replies to ASR."""

import argparse
import hashlib
import json
import wave
from pathlib import Path

from openai import OpenAI


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    phase = Path(__file__).resolve().parents[2]
    roots = [
        phase / name / "results" for name in ("neural_speech", "correction_listener")
    ]
    run = args.run.resolve()
    if not any(run.is_relative_to(root) for root in roots):
        parser.error(
            "Expected a synthetic replay under neural_speech/results or correction_listener/results"
        )
    paths = sorted(run.glob("answer-*.wav"))
    if not paths and (run / "corrected-reply.wav").exists():
        paths = [run / "corrected-reply.wav"]
    if not paths:
        parser.error("No generated answers in this run")
    output = run / "transcripts.json"
    records = json.loads(output.read_text()) if output.exists() else {}
    client = OpenAI(timeout=60, max_retries=2)
    for wav in paths:
        with wave.open(str(wav)) as audio:
            if not audio.getnframes():
                parser.error(f"No generated speech frames in {wav.name}")
        digest = hashlib.sha256(wav.read_bytes()).hexdigest()
        if records.get(wav.name, {}).get("sha256") != digest:
            with wav.open("rb") as stream:
                result = client.audio.transcriptions.create(
                    model="gpt-4o-mini-transcribe",
                    language="en",
                    file=("reply.wav", stream, "audio/wav"),
                )
            records[wav.name] = {
                "sha256": digest,
                "model": "gpt-4o-mini-transcribe",
                "transcript": result.text,
            }
            tmp = output.with_suffix(".tmp")
            tmp.write_text(json.dumps(records, indent=2) + "\n")
            tmp.replace(output)
        print(wav.name, records[wav.name]["transcript"], flush=True)


if __name__ == "__main__":
    main()
