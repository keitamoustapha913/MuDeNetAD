import unittest

import numpy as np
import torch

from context_tint import Tint, fields, measure, residual
from context_tint_report import proposals, results


class TintTests(unittest.TestCase):
    def test_equal_brightness(self):
        image = np.full((64, 64, 3), 100, np.uint8)
        altered = image.copy()
        altered[16:48, 16:48] = [130, 100, 70]
        a, b = measure(image), measure(altered)
        torch.testing.assert_close(a[..., :4], b[..., :4])
        model = torch.nn.Linear(4, 4)
        with torch.no_grad():
            model.weight.zero_()
            model.bias.zero_()
            _, scale = residual(model, a)
            self.assertTrue((scale > 0).all())
            self.assertTrue(all(f.max() == 0 for f in fields([model], a)))
            self.assertTrue(all(f.max() > 0 for f in fields([model], b)))
        m = Tint([model], [(2, 1)] * 2)
        empty = np.zeros((64, 64), bool)
        self.assertTrue(m.refine(altered, empty)[32, 32])
        self.assertFalse(m.refine(image, empty).any())
        prior = ~empty
        self.assertIs(m.refine(None, prior), prior)

    def test_sets(self):
        rows = {"x": [[6, 3, 6], [6, 2, 7], [6, 1, 2]]}
        options = proposals(rows, {"x": 6})
        self.assertEqual(options["union"]["x"], [1, [6, 4, 11]])
        self.assertEqual(options["joint"], options["fine"])
        rows["x"][2] = [6, 0, 4]
        with self.assertRaises(ValueError):
            proposals(rows, {"x": 6})

    def test_archive(self):
        self.assertEqual(len(list(results())), 189)

    def test_conditional_slope(self):
        from context_tint_pair import whiten

        model = torch.nn.Linear(4, 5)
        with torch.no_grad():
            model.weight.zero_()
            model.bias.zero_()
            model.bias[-1] = torch.atanh(torch.tensor(0.5))
            z, _ = whiten(model, torch.tensor([[0.0, 0.0, 0.0, 0.0, 3.0, 3.0]]))
            self.assertAlmostEqual(float(z[0, 1]), 0.0, places=5)
            self.assertGreater(float(z[0, 0]), 0.0)

    def test_scale_confirmation(self):
        from context_tint_confirm import Confirmed

        im = np.zeros((48, 48, 3), np.uint8)
        m = Confirmed([], [(2, 1)] * 4)
        m.expanded = np.full(4, 4.0)
        signal = np.zeros((12, 12), np.float32)
        signal[3, 3] = 3
        m.scores = lambda *_: (signal, signal, signal, signal.T)
        prior = np.zeros((48, 48), bool)
        self.assertTrue(m.refine(im, prior, "scales").any())
        self.assertIs(m.refine(im, prior, "expanded"), prior)
        m.scores = lambda *_: (signal, signal, signal, signal[::-1])
        self.assertIs(m.refine(im, prior, "scales"), prior)
        existing = ~prior
        self.assertIs(m.refine(None, existing, "scales"), existing)
