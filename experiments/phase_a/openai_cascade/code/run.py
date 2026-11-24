"""Run one synthetic spoken correction through a hosted ASR–LLM–TTS cascade."""
from experiments.runs import new_run_path

import argparse
import sys
import hashlib
import json
import os
from pathlib import Path
import shutil
import time
import wave

from experiments.audio import RATE

PROMPT = "Repeat the corrected code. A one four eight. Correction. A one eight four."


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    default_wav = Path(__file__).resolve().parents[1] / "data/correction.wav"
    parser.add_argument("--wav", default=default_wav, type=Path, help="approved synthetic mono 24 kHz PCM16 WAV")
    parser.add_argument("--out", type=Path, default=new_run_path(__file__))
    parser.add_argument("--voice", default="alloy")
    parser.add_argument("--asr", default="gpt-4o-mini-transcribe")
    parser.add_argument("--llm", default="gpt-4.1-mini")
    parser.add_argument("--tts", default="gpt-4o-mini-tts")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("--out must be a new directory")
    if not os.getenv("OPENAI_API_KEY"):
        parser.error("supply OPENAI_API_KEY in the shell or run uv with --env-file .env")
    from openai import OpenAI
    client = OpenAI(max_retries=0, timeout=60)
    args.out.mkdir(parents=True)
    wav = args.out / "input.wav"
    shutil.copyfile(args.wav, wav)
    with wave.open(str(wav)) as source:
        if source.getparams()[:3] != (1, 2, RATE):
            parser.error("expected mono 24 kHz PCM16")
        pcm_hash = hashlib.sha256(source.readframes(source.getnframes())).hexdigest()
    start = time.perf_counter()
    with wav.open("rb") as audio:
        transcript = client.audio.transcriptions.create(model=args.asr, file=audio, language="en").text
    transcribed = time.perf_counter()
    reply = client.responses.create(model=args.llm, instructions="Answer the speaker briefly in plain English.",
                                    input=transcript, store=False).output_text.strip()
    generated = time.perf_counter()
    if not reply:
        raise ValueError("empty LLM response")
    speech = client.audio.speech.with_streaming_response.create(
        model=args.tts, voice=args.voice, input=reply, response_format="pcm"
    )
    received = 0
    first_sample = None
    with speech as stream, wave.open(str(args.out / "response.wav"), "wb") as output:
        output.setparams((1, 2, RATE, 0, "NONE", "PCM"))
        trailing = b""
        for chunk in stream.iter_bytes():
            data = trailing + chunk
            boundary = len(data) - len(data) % 2
            trailing = data[boundary:]
            if boundary:
                if first_sample is None:
                    first_sample = time.perf_counter()
                output.writeframesraw(data[:boundary])
                received += boundary
        if trailing or first_sample is None:
            raise ValueError("TTS returned incomplete PCM")
    report = dict(provider="openai", output_samples=received // 2, input_pcm_sha256=pcm_hash, transcript=transcript, reply=reply,
                  asr=args.asr, llm=args.llm, tts=args.tts, voice=args.voice,
                  asr_ms=(transcribed-start)*1000, llm_ms=(generated-transcribed)*1000,
                  tts_first_sample_ms=(first_sample-generated)*1000,
                  input_complete_to_first_pcm_ms=(first_sample-start)*1000,
                  total_ms=(time.perf_counter()-start)*1000)
    if args.wav.resolve() == default_wav:
        report.update(prompt=PROMPT, expected_code="A184")
    (args.out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"Results saved to {args.out}", file=sys.stderr)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
