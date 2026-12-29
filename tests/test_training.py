"""Verify the actual sampling schedule and loss functions without training a model."""

import unittest
from collections import Counter
from types import SimpleNamespace

import numpy as np
import torch

from detector import encode, pack, view
from training import alignment, document, spans


class TestTraining(unittest.TestCase):
    def test_sampler(self):
        slots = Counter()
        steps = list(document.plan(np.arange(2800)))
        self.assertEqual(len(steps), 875)
        for j, (epoch, pair) in enumerate(steps):
            self.assertTrue(np.all(pair[::2] % 6 == 0))
            self.assertTrue(np.all(pair[::2] // 6 == pair[1::2] // 6))
            self.assertTrue(np.all(pair[1::2] % 6 != 0))
            slots.update(pair[1::2])
            keys, extra = document.training_views(pair, j)
            self.assertEqual(
                (len(pair), len(keys), len(set(extra)), sum(x % 2 for x in extra)),
                (32, 40, 8, 4),
            )
            for k, origin in zip(keys[32:], extra, strict=True):
                self.assertNotEqual(k, keys[origin])
        self.assertEqual(slots, Counter(i for i in range(16800) if i % 6))

    def test_objectives(self):
        z = torch.zeros(40, requires_grad=True)
        loss, m = document.terms(z, 32, torch.arange(8))
        self.assertAlmostEqual(
            float(loss.detach()), np.log(2) + 0.2 * np.log1p(np.exp(1)), places=6
        )
        loss.backward()
        self.assertTrue(torch.isfinite(z.grad).all())
        self.assertEqual(
            spans.window_targets(np.array([0, 1, 2]), np.eye(3, dtype=int)), (7, 1)
        )
        cost = spans.span_loss(torch.zeros(1, 15), torch.tensor([4]))
        self.assertAlmostEqual(cost.item(), np.log(15), places=6)

    def test_normalization(self):
        self.assertEqual(view("  ab[12]  cd   42 "), "ab cd")
        self.assertEqual(view("山 川 [4]"), "山川")
        self.assertEqual(view("ά", "plain"), "α")
        self.assertIsNone(alignment.align("abc", "abc", "local", "la"))

    def test_lengths(self):
        tok = SimpleNamespace(
            base=SimpleNamespace(
                encode=lambda *a, **k: SimpleNamespace(ids=list(range(3000)))
            ),
            pad_token_id=248044,
        )
        seq = encode(tok, "test", "canonical")
        self.assertEqual(seq, list(range(1024)) + list(range(1977, 3000)) + [248044])
        x, n = pack([seq], torch.device("cpu"))
        self.assertEqual((tuple(x.shape), n.item()), ((1, 2048), 2047))


if __name__ == "__main__":
    unittest.main()
