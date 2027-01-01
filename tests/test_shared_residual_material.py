import unittest
from types import SimpleNamespace
from unittest.mock import patch

import cv2 as cv
import numpy as np
import torch

from normal_parts import shared_residual_material as study


class MaterialTest(unittest.TestCase):
    def test_consumed_areas_follow_rotation_and_length(self):
        support = np.ones((96, 128), "B")
        part = (1, 0, np.array([80, 55]), 90, None)
        short, long = [
            study.remaining([(10, 10)], [part], support, length) for length in (32, 60)
        ]
        self.assertEqual(short[48, 52], 0)
        self.assertEqual(short[322, 322], 1)
        self.assertEqual(long[322, 322], 0)
        self.assertEqual(long[222, 422], 1)
        self.assertTrue(support.all())

    def test_uniform_surface(self):
        x = study.features(np.full((440, 640, 3), 128, "B"))
        self.assertEqual(x.shape, (220, 320, 13))
        np.testing.assert_array_equal(x[:, :, 0], 1)
        np.testing.assert_array_equal(x[:, :, 1:], 0)

    def test_rank_by_interior_support(self):
        signal = np.zeros((100, 100), bool)
        signal[:25] = True
        signal[50:60, 50:60] = True
        allowed = np.ones(signal.shape, "B")
        interior = np.zeros_like(allowed)
        size, mask = study.strongest(signal, allowed, interior)
        self.assertEqual(size, 0)
        self.assertFalse(mask.any())
        interior[45:65] = 1
        size, mask = study.strongest(signal, allowed, interior)
        self.assertEqual(size, 100)
        self.assertFalse(mask[:25].any())
        self.assertTrue(mask[55, 55])

    def test_grow_preserves_hole_and_skips_neighbor(self):
        gray = np.zeros((200, 200), "B")
        seed = np.zeros_like(gray)
        for radius, value in [(50, 150), (18, 0)]:
            cv.circle(gray, (90, 90), radius, value, -1)
            cv.circle(seed, (90, 90), radius, 1, 6)
        cv.circle(gray, (170, 90), 10, 150, -1)
        grown = study.grow(gray, seed.astype(bool), np.ones_like(gray))
        self.assertTrue(grown[90, 123])
        self.assertFalse(grown[90, 90])
        self.assertFalse(grown[90, 170])
        self.assertTrue(grown[seed > 0].all())

    def test_review_has_priority(self):
        prev = np.eye(4, dtype=bool)
        silent = np.zeros_like(prev)
        new = ~prev
        reviewed = {"prior": silent, "complete": prev}
        self.assertIs(study.combine({"material": new}, reviewed)["material"], prev)
        reviewed["complete"] = silent
        out = study.combine({"material": new}, reviewed)
        self.assertIs(out["material"], new)
        self.assertIs(out["both"], silent)

    @patch.object(study, "spectrum", return_value=None)
    def test_explain_requires_enough_matches(self, _):
        model = study.Material.__new__(study.Material)
        model.count = 2
        model.lengths = [32, 46]
        ds = ["first", "second", "third"]
        model.selected = lambda row: {"neural": [2]}
        self.assertEqual(model.explain(None, ds), ds[:2])
        model.selected = lambda row: {"neural": [0, 2]}
        self.assertEqual(model.explain(None, ds), [ds[0], ds[2]])

    def test_fit_preserves_random_state_and_handles_no_examples(self):
        inv = SimpleNamespace(
            count=2,
            lengths=[32, 46],
            rest=SimpleNamespace(area=np.ones((96, 128), "B")),
        )
        im = np.full((440, 640, 3), 110, "B")
        state = torch.get_rng_state()
        self.assertIsNone(study.fit([im], [[]], [[]], inv, 7, steps=1))
        model = study.fit([im], [[(40, 40)]], [[]], inv, 7, steps=1)
        self.assertFalse(model.training)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
