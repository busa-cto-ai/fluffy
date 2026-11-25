"""Generate the additional training pairs and reserved inputs for the second B1 fit."""

import argparse
import json
from pathlib import Path

from .build import answer_pairs, write_wav

TRAIN = (
    ("today", "Today I choose {}.", "Which color did I choose?"),
    ("pick", "I pick {}.", "Tell me my color."),
    ("answer", "My answer is {}.", "Tell me my color."),
    ("select", "I select {} this time.", "Which color did I choose?"),
)
RESERVED = (
    ("say", "The color I say is {}.", "Tell me my color."),
    ("want", "I want {} today.", "Which color did I choose?"),
)


ONSET_CONFIRMATION = (
    ("vote", "My vote is {}.", "Tell me my color."),
    ("went", "I went with {} this time.", "Which color did I choose?"),
)


BLOCK_CONFIRMATION = (
    ("settled", "I settled on {}.", "Tell me my color."),
    ("choice", "For this round my choice is {}.", "Which color did I choose?"),
)


def build(out, train, *, reserved=RESERVED, prefix="b1v2"):
    out.mkdir(parents=True, exist_ok=False)
    voices = ("kal", "rms") if train else ("kal", "awb")
    forms = TRAIN if train else reserved
    rows = []
    for voice in voices:
        for gap in (3, 9):
            for form in forms:
                # Keep statement onset constant across forms and labels.
                for family, color, user, reply, response, duration, end in answer_pairs(
                    voice, [form], gap_ticks=gap
                ):
                    name = f"{prefix}-{voice}-{family}-gap{gap}-{color}"
                    wav = name + "-user.wav"
                    write_wav(out / wav, user)
                    row = {
                        "session_id": name,
                        "speaker": voice,
                        "family": family,
                        "expected": color,
                        "prompt_end_tick": end,
                        "gap_ticks": gap,
                        "language": "en",
                        "transcript": form[1].format(color) + " " + form[2],
                    }
                    if train:
                        target = name + "-assistant.wav"
                        write_wav(out / target, reply)
                        row.update(
                            user_wav=wav,
                            assistant_wav=target,
                            role={"version": 1, "instruction": "", "concepts": ""},
                            pack={"scope": "b1", "documents": []},
                            actions=[],
                            events=[],
                            speech_intervals=[[response, response + duration]],
                        )
                    else:
                        row.update(wav=wav, changed="reserved-" + voice)
                    rows.append(row)
    (out / "manifest.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=("train", "reserved"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    build(args.out, args.split == "train")
