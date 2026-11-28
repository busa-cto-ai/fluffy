"""Compare a reader-only candidate on matched microphone recordings and revision swaps."""

import argparse
import json
from pathlib import Path

import torch

from src.admission import file_hash
from src.model_store import MODELS, verify_release

from .context_review import report
from .corpus import write_json
from .listener_review import matched_replay, read


def matched(parent, child, panel, weights):
    tables = []
    for d, expected in zip((parent, child), weights, strict=True):
        logs = read(d / "report.json")
        assert (
            logs["weights"] == expected
            and logs["split"] == "development"
            and logs["panel"] == panel
        )
        rows = [
            json.loads(line) for line in (d / "traces.jsonl").read_text().splitlines()
        ]
        table = {(r["question"], r["condition"]): r for r in rows}
        assert len(table) == len(rows) == logs["trials"]
        tables.append(table)
    old, new = tables
    assert old.keys() == new.keys()
    for key, b in new.items():
        a = old[key]
        if any(
            a[k] != b[k] for k in ("input_sha256", "expected", "expected_utterance")
        ) or any(
            a["result"].get(k) != b["result"].get(k)
            for k in (
                "site",
                "field",
                "day",
                "query",
                "candidates",
                "source",
                "version",
            )
        ):
            raise ValueError(
                f"Audio, gold labels or pre-reader decisions changed at {key}"
            )
    if panel != "passage-status":
        return len(new)

    def paired(table):
        return {
            k: sum(
                r[k] and table[(q, "second_current")][k]
                for (q, c), r in table.items()
                if c == "first_current"
            )
            for k in (
                "source_correct",
                "span_correct",
                "content_correct",
                "spoken_correct",
            )
        }

    return {
        "recordings": len(new) // 2,
        "parent_both": paired(old),
        "candidate_both": paired(new),
        "parent": read(parent / "report.json")["scores"],
        "candidate": read(child / "report.json")["scores"],
    }


def review(study, parent, candidate, gate_study=None):
    recipe = read(MODELS / (candidate.name + ".json"))
    base = read(MODELS / (parent.name + ".json"))
    verify_release(candidate.name, MODELS / "weights" / candidate.name)
    assert set(base["files"]) == set(recipe["files"])
    assert {k for k in base["files"] if base["files"][k] != recipe["files"][k]} == {
        "reader.pt"
    }
    assert all(
        base[k] == recipe[k]
        for k in ("language", "assistant_voice", "reader_query", "acoustic_corpus")
    )
    weights = [
        {
            k: r["files"][k + ".pt"]["sha256"]
            for k in ("listener", "retrieval", "reader", "voice")
        }
        for r in (base, recipe)
    ]
    bundles = [
        torch.load(
            MODELS / "weights" / d.name / "reader.pt",
            map_location="cpu",
            weights_only=True,
        )["weights"]
        for d in (parent, candidate)
    ]
    old, new = bundles
    if new.keys() - old.keys() != {"superseded.weight", "superseded.bias"} or not all(
        torch.equal(t, new[k]) for k, t in old.items()
    ):
        raise ValueError("Parent span parameters changed")
    training = read(study / "training/fit.json")
    gate_study = gate_study or study
    gate = read(gate_study / "applicability/fit.json")
    selection = read(gate_study / "applicability/selection.json")
    assert (
        training["provenance"]["parent"]
        == gate["provenance"]["parent"]
        == weights[0]["reader"]
    )
    assert selection["sha256"] == weights[1]["reader"]
    contexts = [
        report(study / "parent", study / "parent-oracle.json"),
        report(candidate / "passage-context", candidate / "passage-oracle.json"),
    ]
    status = matched(
        study / "parent-status", candidate / "passage-status", "passage-status", weights
    )
    counts = {
        "passage-status": status["recordings"] * 2,
        "passage-context": matched(
            study / "parent", candidate / "passage-context", "passage-context", weights
        ),
    }
    parent_card = read(MODELS.parent / base["scorecard"])
    ordinary = {}
    for panel in ("interventions", "weekdays"):
        counts[panel] = matched(parent / panel, candidate / panel, panel, weights)
        ordinary[panel] = matched_replay(
            parent, candidate, panel, weights[1], parent_card
        )
    first, second = [r["scores"] for r in contexts]
    reg = [parent_card["panels"], ordinary]
    gates = {
        "improved_fourteen": all(
            second[k]["spoken_correct"] > first[k]["spoken_correct"]
            for k in ("fourteen_after", "fourteen_split", "fourteen_before")
        ),
        "improved_history": second["history_only"]["spoken_correct"]
        > first["history_only"]["spoken_correct"],
        "improved_status_pairs": status["candidate_both"]["spoken_correct"]
        > status["parent_both"]["spoken_correct"],
    }
    for name, fn in (
        (
            "both_revisions",
            lambda s: s["interventions"]["scores"]["both_versions_spoken_correct"],
        ),
        (
            "empty_abstentions",
            lambda s: s["interventions"]["scores"]["empty"]["spoken_correct"],
        ),
        (
            "weekdays",
            lambda s: sum(
                s["weekdays"]["scores"][k]["spoken_correct"]
                for k in ("default", "exception")
            ),
        ),
    ):
        gates[name] = fn(reg[1]) >= fn(reg[0])
    result = {
        "id": candidate.name,
        "parent": parent.name,
        "split": "development",
        "manifest_sha256": file_hash(MODELS / (candidate.name + ".json")),
        "weights": weights[1],
        "reader_query": recipe["reader_query"],
        "speech_folder": recipe["acoustic_corpus"],
        "full_reader_fit": {
            "curve": training["history"],
            "selection": read(study / "training/selection.json"),
        },
        "applicability_fit": {
            "provenance": gate["provenance"],
            "curve": gate["history"],
            "selection": selection,
        },
        "matched_recordings_and_upstream_decisions": counts,
        "context": {"parent": contexts[0], "candidate": contexts[1]},
        "status_swap": status,
        "panels": ordinary,
        "development_gates": gates,
        "voice_review": {
            "scorecard": base["scorecard"],
            "blind_key_sha256": parent_card["blind_key_sha256"],
            "voice_sha256": weights[1]["voice"],
            "verdict_at_evaluation": parent_card["human_voice_verdict"],
        },
        "scope": "Development recordings from one synthetic caller. The two context panels use 45 of the 90 ordinary recordings and nine fictional handbooks. Labels for each rule are explicit. Sealed test excluded.",
    }
    paced = {}
    for name in ("interruption", "revisions"):
        p = candidate / name / "score.json"
        if p.exists():
            probe = read(p)
            assert probe["browser"]["grounding_checkpoints"] == weights[1]
            assert (
                probe["browser"]["captured_question_sha256"]
                == parent_card["paced"][name]["browser"]["captured_question_sha256"]
            )
            paced[name] = probe
    result["paced"] = paced
    long_paced = candidate / "paced-context/score.json"
    if long_paced.is_file():
        trial = read(long_paced)
        assert trial["browser"]["grounding_checkpoints"] == weights[1]
        result["paced"]["passage_context"] = trial
    if (gate_study / "transfer.json").is_file():
        transfer = read(gate_study / "transfer.json")
        assert weights[1]["reader"] in {
            r["sha256"] for r in transfer["readers"].values()
        }
        result["reader_language_transfer"] = transfer
        crossed = gate_study / "transfer-crossed.json"
        if crossed.is_file():
            result["crossed_reader_language_transfer"] = read(crossed)
    result["development_gates_pass"] = all(gates.values())
    write_json(MODELS.parent / recipe["scorecard"], result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("study", "parent", "candidate"):
        p.add_argument(key, type=Path)
    p.add_argument("--gate-study", type=Path)
    a = p.parse_args()
    review(a.study, a.parent, a.candidate, a.gate_study)
