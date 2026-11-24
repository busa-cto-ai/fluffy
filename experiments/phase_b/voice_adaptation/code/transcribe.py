"""Transcribe only the synthetic assistant WAVs from a B1 replay."""
import argparse
import hashlib
import json
from pathlib import Path

from openai import OpenAI


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--arm", help="transcribe a single completed arm in the run report")
    args = parser.parse_args()
    report = json.loads((args.run / "report.json").read_text())
    model = "gpt-4o-mini-transcribe"
    completed = [name for name, data in report.items() if isinstance(data, dict) and "cases" in data]
    arms = [args.arm] if args.arm else completed
    if not arms or any(arm not in completed for arm in arms):
        parser.error("Select a completed evaluation arm in report.json")
    client = OpenAI(timeout=60, max_retries=2)
    cache = {}
    for previous in args.run.glob("*/*/audio_transcription.json"):
        record = json.loads(previous.read_text())
        if record.get("model") == model and "wav_sha256" in record:
            cache[record["wav_sha256"]] = record["transcript"]
    for arm in arms:
        for case in report[arm]["cases"]:
            folder = args.run / arm / case["id"]
            dest = folder / "audio_transcription.json"
            if dest.exists():
                continue
            wav = folder / "response.wav"
            digest = hashlib.sha256(wav.read_bytes()).hexdigest()
            if digest not in cache:
                with wav.open("rb") as audio:
                    result = client.audio.transcriptions.create(model=model, file=audio, language="en")
                cache[digest] = result.text
            record = dict(model=model, transcript=cache[digest], wav_sha256=digest)
            dest.write_text(json.dumps(record, indent=2) + "\n")
            print(arm, case["id"], cache[digest], flush=True)


if __name__ == "__main__":
    main()
