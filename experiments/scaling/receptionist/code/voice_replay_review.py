"""Audit the clause-trained voice in the receptionist bundle on matched development replays."""

import argparse
from pathlib import Path

from src.admission import file_hash
from src.model_store import MODELS, verify_release

from .bundle import COMPONENTS
from .corpus import write_json
from .listener_review import matched_replay, read


def review(candidate, baseline, training):
    recipe = read(MODELS / (candidate.name + ".json"))
    parent_recipe = read(MODELS / (baseline.name + ".json"))
    verify_release(candidate.name, MODELS / "weights" / candidate.name)
    if (
        recipe["files"].keys() != parent_recipe["files"].keys()
        or {k for k, v in recipe["files"].items() if v != parent_recipe["files"][k]}
        != {"voice.pt"}
        or any(
            recipe[k] != parent_recipe[k]
            for k in ("reader_query", "acoustic_corpus", "assistant_voice", "language")
        )
    ):
        raise ValueError("Expected a renderer-only intervention")
    weights = {k: recipe["files"][k + ".pt"]["sha256"] for k in COMPONENTS}
    parent = read(MODELS.parent / parent_recipe["scorecard"])
    parent.update(
        reader_query=parent_recipe["reader_query"],
        speech_folder=parent_recipe["acoustic_corpus"],
    )
    selection = read(training / "selection.json")
    if (
        selection["selected_sha256"] != weights["voice"]
        or selection["parent_sha256"] != parent["weights"]["voice"]
    ):
        raise ValueError("Run and manifest disagree about the selected renderer")
    panels = {
        k: matched_replay(baseline, candidate, k, weights, parent, voice_only=True)
        for k in ("interventions", "weekdays")
    }
    paced = {
        k: read(candidate / k / "score.json") for k in ("interruption", "revisions")
    }
    for name, result in paced.items():
        if (
            result["browser"]["grounding_checkpoints"] != weights
            or result["browser"]["captured_question_sha256"]
            != parent["paced"][name]["browser"]["captured_question_sha256"]
        ):
            raise ValueError("Wrong paced bundle or changed input audio")
    facts = read(candidate / "dev-facts/comparison.json")["runs"]["candidate"]
    pause = read(candidate / "pauses/report.json")
    pitch = read(candidate / "pitch-confirmations/report.json")
    long = read(candidate / "long-articulation/report.json")
    blind = read(candidate / "blind-review-key.json")
    if {
        facts["voice_sha256"],
        pause["voice_sha256"]["candidate"],
        pitch["voice_sha256"],
        long["voice_sha256"],
        blind["voice_sha256"],
    } != {weights["voice"]}:
        raise ValueError("Acoustic panels used different renderers")
    if {
        pause["codec_sha256"],
        pitch["codec_sha256"],
        long["codec_sha256"],
        blind["codec_sha256"],
    } != {recipe["files"]["mimi.safetensors"]["sha256"]}:
        raise ValueError("Acoustic controls used a different codec")
    if any(
        file_hash(candidate / "blind-review" / r["clip"]) != r["sha256"]
        for r in blind["clips"]
    ):
        raise ValueError("Blind waveform differs from the key")
    key_hash = file_hash(candidate / "blind-review-key.json")
    results = (MODELS.parent / recipe["scorecard"]).parent
    verdict = "pending"
    for path in sorted(results.glob("voice-review-*.json")):
        recorded = read(path)
        if (
            recorded.get("blind_key_sha256") == key_hash
            and recorded["voice_sha256"] == weights["voice"]
        ):
            verdict = recorded["decision"]
    report = {
        "id": candidate.name,
        "split": "development",
        "manifest_sha256": file_hash(MODELS / (candidate.name + ".json")),
        "weights": weights,
        "reader_query": recipe["reader_query"],
        "speech_folder": recipe["acoustic_corpus"],
        "training": selection,
        "factual_utterances": {
            k: v for k, v in facts.items() if k not in ("phrases", "source")
        },
        "clause_utterances": {"count": long["utterances"], "scores": long["scores"]},
        "pause_pairs": {
            "qualified": pause["qualified_controls"],
            **pause["candidates"]["candidate"],
        },
        "terminal_intonation": pitch["summary"],
        "panels": panels,
        "paced": paced,
        "matched_upstream_decisions": sum(
            panel["matched_trials"] for panel in panels.values()
        ),
        "blind_audio": str(candidate / "blind-review"),
        "blind_key_sha256": key_hash,
        "scope": "Ninety recordings from one synthetic development caller; both panels reuse the inputs. The 24 articulation clips contain 12 word sequences in two punctuation variants.",
        "human_voice_verdict": verdict,
        "final_evaluation": "sealed",
    }
    write_json(MODELS.parent / recipe["scorecard"], report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("candidate", "baseline", "training"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    review(a.candidate, a.baseline, a.training)
