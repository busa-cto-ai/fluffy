import unittest

import torch

from .service_fusion import ServiceAttention, clock_tokens
from .service_fusion_data import documents, questions


class ServiceFusionTest(unittest.TestCase):
    def test_service_is_the_only_label_that_changes_within_a_caller_pair(self):
        for split in ("train", "test"):
            rows = list(questions(split))
            for (voice, words, left), (other_voice, question, right) in zip(
                rows[::2], rows[1::2], strict=True
            ):
                self.assertEqual(voice, other_voice)
                self.assertNotEqual(words, question)
                self.assertEqual(left[1:], right[1:])
                self.assertEqual([left[0], right[0]], [0, 1])
            for _, gold in documents(split):
                self.assertFalse(torch.any(gold[0] == gold[1]))

    def test_slot_control_cannot_distinguish_audio_and_zero_values_remove_the_read(
        self,
    ):
        torch.manual_seed(37)
        head = ServiceAttention("slots")
        speech = torch.randn(2, 9, 192)
        slots = torch.rand(1, 7).expand(2, -1)
        bank = head.publish(torch.randn(1, 6, 768).expand(2, -1, -1))
        clocks = torch.eye(6, dtype=torch.bool)[:2].expand(2, -1, -1)
        masks = [torch.ones(2, size, dtype=torch.bool) for size in (9, 6)]
        scores = head(speech, masks[0], slots, bank, masks[1], clocks)
        torch.testing.assert_close(scores[0], scores[1])
        head.mode = "speech"
        scores = head(speech, masks[0], slots, bank, masks[1], clocks)
        self.assertFalse(torch.allclose(scores[0], scores[1]))
        keys, values, copy = bank
        empty = head(
            speech, masks[0], slots, (keys, values * 0, copy), masks[1], clocks
        )
        self.assertEqual(empty.argmax(1).tolist(), [0, 0])

    def test_equal_clock_literals_keep_distinct_source_occurrences(self):
        text = "09:00 and 09:00"
        spans, mask = clock_tokens(text, [(0, 2), (2, 5), (6, 9), (10, 15)])
        self.assertEqual([s["span"] for s in spans], [[0, 5], [10, 15]])
        self.assertEqual(
            mask.tolist(), [[True, True, False, False], [False, False, False, True]]
        )
