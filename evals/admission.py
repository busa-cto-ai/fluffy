"""Regression checks for reviewed speech boundaries. No model or GPU is needed."""

import json
import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from src import train, train_stage
from src.admission import DATA, Admission, row_hash
from src.shards import Corpus, repack

ROOT = DATA.parent
B1 = ROOT / "experiments/phase_b/b1_speech/data/paired-v1"


class SpeechAdmission(unittest.TestCase):
    def test_b1_training_waveforms_excluded_from_reserved_splits(self):
        for entries in Admission().inputs.values():
            if any(
                r["source"] == "b1-flite" and r["split"] == "train" for r in entries
            ):
                self.assertEqual({r["split"] for r in entries}, {"train"}, entries)

    def test_released_splits_and_repacking(self):
        reviews = Admission()
        for folder, split in (("train", "train"), ("heldout", "evaluation")):
            path = B1 / folder
            rows = [
                json.loads(line)
                for line in (path / "manifest.jsonl").read_text().splitlines()
            ]
            for row in rows:
                reviews.source(path, row, {"paired"}, {split})
            corpus = Corpus([path / "codec"])
            corpus.admit(reviews, split, "paired")
            with self.assertRaisesRegex(ValueError, "Ineligible"):
                corpus.admit(reviews, "development", "paired")
            with tempfile.TemporaryDirectory() as temp:
                dest = Path(temp) / "shards"
                repack([path / "codec"], dest, 32768)
                packed = Corpus([dest])
                packed.admit(reviews, split, "paired")
                self.assertEqual(
                    [row["sha256"] for _, row in packed.entries],
                    [row["sha256"] for _, row in corpus.entries],
                )

    def test_review_binds_panel_words_and_audio(self):
        reviews = Admission()
        for folder in ("evidence-panel", "evidence-panel-openai-v1"):
            root = DATA / folder
            for row in json.loads((root / "panel.json").read_text()):
                reviews.source(root, row, {"panel"}, {"evaluation"})
                with self.assertRaisesRegex(ValueError, "Unreviewed"):
                    reviews.source(
                        root, row | {"variants": [["autre réponse", "oui"]]}, {"panel"}
                    )
            with tempfile.TemporaryDirectory() as tmp:
                changed = Path(tmp) / row["wav"]
                changed.write_bytes((root / row["wav"]).read_bytes() + b"changed")
                with self.assertRaisesRegex(ValueError, "Unreviewed"):
                    reviews.source(Path(tmp), row, {"panel"})

    def test_language_provenance_and_output_roles(self):
        # Model a future reviewed mono source without adding speech to the project ledger.
        with (DATA / "librispeech/train.jsonl").open() as rows:
            row = json.loads(next(rows))
        ref = {
            "id": row["session_id"],
            "kind": "input",
            "source": "librispeech",
            "split": "train",
            "language": "en",
            "input_speaker": row["group"],
            "review": "test-only reviewed example",
            "row_sha256": row_hash(row),
            "input_sha256": "1" * 64,
            "codec_sha256": "2" * 64,
        }
        idx = [{"session_id": ref["id"], "sha256": ref["codec_sha256"]}]
        for change in (
            {"language": "fr"},
            {"language": "mixed"},
            {"review": ""},
            {"input_speaker": "unknown"},
            {"kind": "mono_target"},
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                Admission()._add(ref | change)
        reviews = Admission()
        reviews._add(ref)
        reviews.codec(idx, "train", "input")
        with self.assertRaisesRegex(ValueError, "Ineligible"):
            reviews.codec(idx, "train", "mono_target")
        for kind in ("mono_target", "paired"):
            foreign_voice = ref | {
                "source": "example",
                "kind": kind,
                "target_speaker": "other/reader",
                "target_sha256": "3" * 64,
            }
            wrong = Admission()
            wrong._add(foreign_voice)
            with self.assertRaisesRegex(ValueError, "voice"):
                wrong.codec(idx, "train", kind)
            good = Admission()
            good._add(
                foreign_voice
                | {"input_speaker": good.voice, "target_speaker": good.voice}
            )
            good.codec(idx, "train", kind)

    def test_trainers_reject_before_model_construction(self):
        config = ROOT / "src/presets/pilot.json"
        heldout = B1 / "heldout/codec"
        with (
            patch.object(
                train, "Policy", side_effect=AssertionError("constructed policy")
            ),
            self.assertRaisesRegex(ValueError, "Ineligible"),
        ):
            train.train(SimpleNamespace(config=config, device="cpu", data=heldout))
        args = SimpleNamespace(
            config=config,
            stage="duplex",
            train_data=[B1 / "train/codec"],
            val_data=[heldout],
        )
        with (
            patch.object(
                train_stage,
                "StageModel",
                side_effect=AssertionError("constructed policy"),
            ),
            self.assertRaisesRegex(ValueError, "Ineligible"),
        ):
            train_stage.run(args, 0, 1, "cpu")

    def test_last_payload_changed_despite_approved_index(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "codec"
            shutil.copytree(B1 / "train/codec", path)
            corpus = Corpus([path])
            file = path / corpus.entries[-1][1]["file"]
            with file.open("ab") as f:
                f.write(b"changed")
            with self.assertRaisesRegex(ValueError, "Changed session"):
                corpus.admit(Admission(), "train", "paired")

    def test_context_and_structural_fixtures(self):
        reviews = Admission()
        pack = DATA / "catalog.json"
        reviews.replay_context(pack, "Answer from authorized documents.", "")
        with self.assertRaisesRegex(ValueError, "Unreviewed role"):
            reviews.replay_context(pack, "Répondez en français.", "")
        corpus = Corpus([DATA / "fixture"])
        corpus.admit(reviews, "fixture", "fixture")
        with self.assertRaisesRegex(ValueError, "Ineligible"):
            corpus.admit(reviews, "train", "paired")

    def test_unreviewed_audio_and_target_substitution(self):
        path = B1 / "train"
        row = json.loads((path / "manifest.jsonl").read_text().splitlines()[0])
        reviews = Admission()
        with tempfile.TemporaryDirectory() as temp:
            temp = Path(temp)
            shutil.copy(path / row["user_wav"], temp / row["user_wav"])
            shutil.copy(path / row["user_wav"], temp / row["assistant_wav"])
            with self.assertRaisesRegex(ValueError, "Assistant WAV"):
                reviews.source(temp, row, {"paired"})
            temp_file = temp / "unreviewed.wav"
            temp_file.write_bytes(b"unreviewed")
            with self.assertRaisesRegex(ValueError, "Unreviewed"):
                reviews.prompt(temp_file, {"train"})
        with self.assertRaisesRegex(ValueError, "Unreviewed"):
            reviews.prompt(path / row["user_wav"], {"train"}, continuation=True)


if __name__ == "__main__":
    unittest.main()
