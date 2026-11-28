"""Release preparation must leave a usable previous bundle or no bundle at all."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src import model_store
from src.admission import file_hash


class ModelStoreTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        models = root / "models"
        models.mkdir()
        self.enterContext(patch.object(model_store, "MODELS", models))
        self.source = root / "voice.pt"
        self.source.write_bytes(b"reviewed voice")
        self.bundle = root / "weights" / "test"
        files = {"voice.pt": {"source": "voice.pt", "sha256": file_hash(self.source)}}
        (models / "test.json").write_text(json.dumps({"files": files}))

    def test_existing_release_is_independent_of_training_run(self):
        model_store.prepare_release("test", self.bundle)
        self.source.unlink()
        model_store.prepare_release("test", self.bundle)
        (self.bundle / "voice.pt").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            model_store.prepare_release("test", self.bundle)
        self.assertEqual((self.bundle / "voice.pt").read_bytes(), b"changed")

    def test_failed_copy_can_be_retried(self):
        self.source.write_bytes(b"wrong version")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            model_store.prepare_release("test", self.bundle)
        self.assertEqual(list(self.bundle.parent.iterdir()), [])
        self.source.write_bytes(b"reviewed voice")
        model_store.prepare_release("test", self.bundle)
        model_store.verify_release("test", self.bundle)

    def test_public_download_uses_pinned_sources_and_checks_all_bytes(self):
        spec = {"source": "missing.pt", "sha256": file_hash(self.source)}
        manifest = {
            "hub_sources": {"fit": {"repo_id": "author/fit", "revision": "aaa"}},
            "files": {
                "voice.pt": {**spec, "hub": "fit"},
                "base/model.bin": {
                    **spec, "repo_id": "upstream/base", "revision": "bbb", "filename": "base.bin"
                },
            },
        }
        (model_store.MODELS / "test.json").write_text(json.dumps(manifest))
        wrong = self.source.with_suffix(".wrong")
        wrong.write_bytes(b"wrong")
        with patch("huggingface_hub.hf_hub_download", side_effect=[self.source, wrong]) as fetch:
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                model_store.prepare_release("test", self.bundle, download=True)
            self.assertFalse(self.bundle.exists())
            self.assertEqual(
                [(args, kwargs["revision"], kwargs["token"]) for args, kwargs in fetch.call_args_list],
                [(("author/fit", "voice.pt"), "aaa", False), (("upstream/base", "base.bin"), "bbb", False)],
            )
        with patch("huggingface_hub.hf_hub_download", return_value=self.source):
            model_store.prepare_release("test", self.bundle, download=True)
        model_store.verify_release("test", self.bundle)
