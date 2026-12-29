import unittest
from unittest.mock import patch

import numpy as np
import torch

from normal_parts import site_profile_views as views
from normal_parts import site_surplus_parts as surplus
from normal_parts import site_template_completion as template


class SurplusPartsTest(unittest.TestCase):
    def setUp(self):
        self.points = np.array([[[60, 90, 0.9], [120, 90, 0.8], [180, 90, 0.7]]])
        self.images = np.zeros((1, 192, 256, 3), "B")
        self.prior = np.ones((192, 256), bool)
        self.fallback = np.zeros_like(self.prior)
        self.fallback[40:60, 40:60] = True

    def review(self, types, *, overlap=False):
        codes = np.array([[[0.0], [1.0]]])
        normal = np.eye(3)[[0, 1, 2]][None]
        if overlap:
            normal[0, 0] = normal[0, 2]
        with (
            patch.object(template, "features"),
            patch.object(template, "partition", return_value=(1, [codes, codes])),
            patch.object(surplus, "fit"),
            patch.object(
                surplus, "classify", side_effect=[normal, np.eye(3)[types][None]]
            ),
            patch.object(
                surplus,
                "outline",
                side_effect=lambda im, p, r, ref: np.indices(im.shape[:2])[1] == p[0],
            ),
        ):
            fn = surplus.train_review(
                [self.images] * 3, ([self.points] * 3, 0.6, 10, None, None), 7
            )
            if fn is None:
                return None
            return fn(0, self.prior, self.fallback)

    def test_selects_all_instances_of_surplus_type(self):
        for types in ([0, 1, 0], [1, 0, 1]):
            mask = self.review(types)
            self.assertTrue(mask[:, 60].all())
            self.assertTrue(mask[:, 180].all())
            self.assertFalse(mask[:, 120].any())

    def test_rejected_peak_restores_independent_decision(self):
        self.assertIs(self.review([0, 1, 2]), self.fallback)

    def test_preserves_other_imbalance_and_ambiguous_types(self):
        for types in ([1, 1, 2], [0, 2, 1], [0, 0, 0]):
            self.assertIs(self.review(types), self.prior)

    def test_declines_when_validation_classes_overlap(self):
        self.assertIsNone(self.review([0, 1, 2], overlap=True))

    def test_low_score_spare_leaves_existing_mask_untouched(self):
        self.points[0, -1, 2] = 0.4
        self.assertIs(self.review([0, 1, 2]), self.prior)

    def test_fallback_requires_majority_and_respects_abstention(self):
        options = [
            ([None, self.fallback], 2),
            ([None, self.fallback], 3),
            ([None, None], 4),
        ]
        with patch.object(
            template, "masks", return_value=[(self.prior, self.prior)] * 3
        ):
            rows = list(
                views.combined(
                    (np.zeros((3, 1)),),
                    0,
                    options,
                    self.prior.shape,
                    with_fallback=True,
                )
            )
        self.assertFalse(rows[0][-1].any())
        self.assertIs(rows[1][-1], self.fallback)
        self.assertIsNone(rows[2][-1])
        self.assertTrue(all(r[4] is self.prior for r in rows))

    def test_alignment_preserves_open_center(self):
        y, x = np.mgrid[-26:27, -26:27]
        ref = ((np.hypot(y, x) > 12) & (np.hypot(y, x) < 21)).astype("f") * 200
        im = np.zeros((480, 640, 3), "B")
        im[74:127, 74:127] = ref[:, :, None]
        mask = surplus.outline(im, np.array([40, 40, 0.8]), 10, ref)
        self.assertTrue(mask[100, 118])
        self.assertFalse(mask[100, 100])

    def test_learns_three_classes_with_seeded_fit(self):
        samples = np.broadcast_to(np.eye(3, dtype="f"), (10, 3, 3)).copy()
        labels = np.tile(np.arange(3), (10, 1))
        state = torch.random.get_rng_state()
        model = surplus.fit(samples, labels, 42)
        np.testing.assert_array_equal(
            surplus.classify(model, samples).argmax(2), labels
        )
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))
