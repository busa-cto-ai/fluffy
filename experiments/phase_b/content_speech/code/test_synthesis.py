"""Check acoustic feedback, embedding entry and the word reset used during training."""

import unittest

import torch

from src.synthesis import BOOKS, START, ContentSpeech


class ContentSpeechTests(unittest.TestCase):
    def test_free_feedback_and_predicted_duration(self):
        torch.manual_seed(12)
        model = ContentSpeech(["open", "door"], max_ticks=3, width=12).eval()
        with torch.no_grad():
            model.duration.weight.zero_()
            model.duration.bias.copy_(torch.tensor([0.0, 1.0, 0.0]))
        previous = []

        def capture(module, inputs):
            self.assertEqual(len(inputs), 3)
            previous.append(inputs[2].clone())

        handle = model.register_forward_pre_hook(capture)
        vectors = model.text_embeddings("Open door.")
        frames = list(model.frames(vectors))
        handle.remove()
        self.assertEqual([first for first, _ in frames], [True, False, True, False])
        for i in (0, 2):
            self.assertEqual(previous[i].tolist(), [[START] * BOOKS])
            self.assertTrue(torch.equal(previous[i + 1], frames[i][1].squeeze(-1)))
        manual = model.content(torch.tensor([0, 1]))
        repeated = list(model.frames(manual))
        for (_, expected), (_, actual) in zip(frames, repeated, strict=True):
            self.assertTrue(torch.equal(expected, actual))

    def test_connected_history_crosses_word_boundary(self):
        model = ContentSpeech(
            ["open", "door"], max_ticks=1, width=12, connected=True
        ).eval()
        received = []
        hook = model.register_forward_pre_hook(
            lambda _, inputs: received.append(inputs[2].clone())
        )
        vectors = model.text_embeddings("open door")
        frames = list(model.frames(vectors))
        hook.remove()
        self.assertEqual([reset for reset, _ in frames], [True, False])
        self.assertTrue(torch.equal(frames[0][1].squeeze(-1), received[1]))
        self.assertFalse(
            torch.equal(
                model.contextualize(vectors)[0], model.contextualize(vectors[:1])[0]
            )
        )

    def test_connected_split_groups_both_prefixes(self):
        from .sentences import split_panel

        panel = split_panel()
        groups = [
            {s.lower().removeprefix("please ") for s in panel[split]}
            for split in ("train", "development", "test")
        ]
        self.assertTrue(groups[0].isdisjoint(groups[1] | groups[2]))
        self.assertTrue(groups[1].isdisjoint(groups[2]))

    def test_unknown_content_is_reported(self):
        model = ContentSpeech(["door"], max_ticks=2, width=4)
        for text in ("car", "...", "23", "döör", ""):
            with self.subTest(text=text), self.assertRaises(ValueError):
                model.text_embeddings(text)
