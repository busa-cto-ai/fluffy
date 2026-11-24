"""Run one baseline on the fixed suite and independently transcribe its returned WAVs."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import wave

DATA = Path(__file__).resolve().parents[1] / "data"
SYSTEMS = {"cascade": "openai_cascade.code.run", "realtime": "openai_realtime.code.run",
           "moshiko": "moshiko_reference.code.probe"}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("system", choices=SYSTEMS)
    p.add_argument("--out", required=True, type=Path, help="shared suite result directory")
    p.add_argument("--transcribe", action="store_true", help="use OpenAI ASR on saved synthetic responses")
    args = p.parse_args()
    if args.transcribe:
        from openai import OpenAI
        client = OpenAI(timeout=60, max_retries=0)
    for case in json.loads((DATA / "cases.json").read_text()):
        wav = DATA / (case["id"] + ".wav")
        out = args.out / args.system / case["id"]
        if args.transcribe:
            result = out / "audio_transcription.json"
            if result.exists():
                continue
            model = "gpt-4o-mini-transcribe"
            with (out / "response.wav").open("rb") as audio:
                transcript = client.audio.transcriptions.create(model=model, file=audio, language="en").text
            result.write_text(json.dumps(dict(model=model, transcript=transcript), indent=2) + "\n")
            print(case["id"], transcript, flush=True)
            continue
        report = out / "report.json"
        if not report.exists():
            # A failed probe can leave diagnostic files. Run again in a fresh suite directory.
            command = [sys.executable, "-m", "experiments.phase_a." + SYSTEMS[args.system]]
            command += [str(wav)] if args.system == "realtime" else ["--wav", str(wav)]
            run = subprocess.run([*command, "--out", str(out)])
            if run.returncode and not (args.system == "moshiko" and report.exists() and run.returncode == 1):
                raise SystemExit(run.returncode)
        with wave.open(str(wav)) as src:
            digest = hashlib.sha256(src.readframes(src.getnframes())).hexdigest()
        if json.loads(report.read_text())["input_pcm_sha256"] != digest:
            raise ValueError(f"fixture mismatch in {report}")


if __name__ == "__main__":
    main()
