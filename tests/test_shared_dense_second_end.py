import unittest

import numpy as np
import torch

from normal_parts import shared_dense_second_end as ends


class SecondEndTests(unittest.TestCase):
    def test_both_crops_look_inward(self):
        image = np.tile(np.arange(200, dtype=np.uint8), (180, 1))
        mask = np.zeros_like(image, bool)
        mask[70:90, 40:161] = True
        crops, span = ends.sample(image, mask, 14)
        self.assertEqual(span, 120)
        self.assertEqual(crops.shape, (2, 57, 72))
        self.assertEqual(sorted(crops[:, 28, 28]), [40, 160])
        self.assertEqual(sorted(crops[:, 28, 38]), [50, 150])

    def test_no_training_examples(self):
        with self.assertRaises(ValueError):
            ends.classify(
                np.zeros((2, 2, 57, 72)), np.array([False, True]), 1, 7, steps=1
            )

    def test_only_training_prefix_influences_fit(self):
        fields = np.random.default_rng(42).integers(256, size=(6, 2, 57, 72))
        state = torch.get_rng_state()
        a = ends.classify(fields, np.ones(6, bool), 4, 7, steps=2)
        fields[-1] = 0
        b = ends.classify(fields, np.ones(6, bool), 4, 7, steps=2)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        np.testing.assert_array_equal(a[:-1], b[:-1])

    def test_either_visible_head_vetoes_missing_end(self):
        logits = np.full((7, 2), -1.0)
        logits[4, 0] = 1
        logits[5, 1] = 1
        blank = np.zeros((4, 4), bool)
        target = ~blank
        outputs = ends.decide(
            np.array([1.0, 2.0, 3.0, 4.0, 0.0, 0.0, 0.0]),
            logits,
            {i: (target, 0) for i in [4, 5, 6]},
            4,
            [blank] * 3,
        )
        self.assertTrue(all(m.any() for m in outputs["geometry"]))
        self.assertEqual(
            [bool(m.any()) for m in outputs["joint"]], [False, False, True]
        )

    def test_replacement_requires_stronger_evidence(self):
        old = np.eye(4, dtype=bool)
        target = np.ones_like(old)
        outputs = ends.decide(
            np.array([1.0, 2.0, 3.0, 4.0, 1.0, 0.0]),
            -np.ones((6, 2)),
            {4: (target, 0), 5: (target, 0)},
            4,
            [old, old],
        )
        self.assertIs(outputs["joint"][0], old)
        self.assertIs(outputs["joint"][1], target)

    def test_visible_end_requires_a_healthy_reference_and_empty_mask(self):
        old = np.eye(4, dtype=bool)
        blank = np.zeros_like(old)
        target = ~blank
        candidates = {4: (target, 16), 5: (target, 16)}

        def decide():
            return ends.decide(
                np.array([1.0, 2.0, 3.0, 4.0, 0.0, 0.0]),
                np.zeros((6, 2)),
                candidates,
                4,
                [blank, old],
            )["joint"]

        self.assertIs(decide()[0], blank)
        candidates[0] = (target, 10)
        self.assertIs(decide()[0], target)
        self.assertIs(decide()[1], old)

    def test_confident_healthy_ends_set_the_size_limit_too(self):
        target = np.ones((4, 4), bool)
        blank = ~target
        candidates = {0: (target, 9), 1: (target, 16), 4: (target, 14)}
        outputs = ends.decide(
            np.array([1.0, 2.0, 3.0, 4.0, 0.0]),
            np.zeros((5, 2)),
            candidates,
            4,
            [blank],
        )
        self.assertIs(outputs["weak_only"][0], target)
        self.assertIs(outputs["joint"][0], blank)
