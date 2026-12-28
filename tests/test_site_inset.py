import unittest
from unittest.mock import Mock

import numpy as np
import torch

from normal_parts.site_inset import Inset, fit, maps, peak, put, residuals


class InsetTest(unittest.TestCase):
    def test_alignment_and_light_change(self):
        rng = np.random.default_rng(42)
        ref = rng.integers(10, 200, (60, 80, 3), dtype=np.uint8)
        im = np.roll(ref, (2, -3), axis=(0, 1)) + 10
        ds = residuals(im, [ref.astype("f"), np.zeros_like(ref, dtype="f")])
        self.assertEqual(peak(ds), 0)
        self.assertGreater(peak(ds[1:]), 0)
        im[20:40, 30:50] = 255
        self.assertGreater(peak(residuals(im, [ref.astype("f")])), 40)

    def test_valid_alternative_prevents_local_alarm(self):
        a = np.full((24, 24), 100, dtype="f")
        b = np.zeros_like(a)
        self.assertEqual(peak([a, b]), 0)
        self.assertEqual(peak([a, a]), 100)

    def test_clipped_coordinates(self):
        patch = np.ones((4, 4), bool)
        m = put((6, 6), patch, -2, 4)
        self.assertEqual(m.sum(), 4)
        self.assertTrue(m[4:, :2].all())
        self.assertFalse(put((6, 6), patch, -10, 0).any())

    def test_no_tracked_parts(self):
        self.assertIsNone(Inset.learn(None, None, None, 7))
        self.assertIsNone(Inset.learn(Mock(tracks=None), None, None, 42))

    def test_reproducible_localization(self):
        clean = np.zeros((48, 48), dtype="f")
        d = clean.copy()
        d[12:36, 12:36] = 120
        state = torch.get_rng_state()
        results = [maps(fit([clean] * 20, 42), d)[1] for _ in range(2)]
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        np.testing.assert_array_equal(*results)
        self.assertTrue(results[0][18:30, 18:30].all())
        self.assertFalse(results[0][:5].any())

    def test_combine_keeps_independent_evidence(self):
        from normal_parts.site_inset import combine

        a = np.zeros((12, 12), bool)
        a[:6] = True
        b = np.zeros_like(a)
        b[7:] = True
        np.testing.assert_array_equal(combine(a, b, 144), a | b)
        b[4:] = True
        self.assertTrue(combine(a, b, 144).all())
        b[:] = False
        b[2:4] = True
        np.testing.assert_array_equal(combine(a, b, 144), b)
