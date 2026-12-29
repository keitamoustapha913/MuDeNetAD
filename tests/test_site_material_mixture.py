import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np
import torch

from normal_parts import site_material_mixture as mixture


class MaterialMixtureTest(unittest.TestCase):
    def test_hue_wraparound(self):
        def sample(hue):
            hsv = np.full((8, 8, 3), (hue, 255, 255), dtype="B")
            return mixture.channels(cv.cvtColor(hsv, cv.COLOR_HSV2BGR))[0, 0]

        self.assertLess(np.linalg.norm(sample(179) - sample(0)), 0.04)
        self.assertGreater(np.linalg.norm(sample(90) - sample(0)), 1.99)

    def test_neighbor_material_cannot_replace_missing_color(self):
        model = torch.nn.Identity(), torch.zeros(2), torch.ones(2)
        values = np.array([[[10, -10], [-10, 10]]] * 17, "f")
        weights = np.array([[1, 0]] * 17, "f")
        weighted = mixture.fractions(model, values, weights)
        equal = mixture.fractions(model, values, np.ones_like(weights))
        np.testing.assert_allclose(weighted[:, 0], 1, atol=1e-6)
        np.testing.assert_allclose(equal, 0.5, atol=1e-6)
        self.assertEqual(weighted.shape, (17, 2))

    def test_limits_ignore_rare_groups_and_use_validation(self):
        train = np.array([[0.2, 0.3, 0.5], [0.4, 0.01, 0.59]])
        val = np.array([[0.1, 0.6, 0.3]])
        np.testing.assert_allclose(mixture.limits(train, val), [0.05, 0, 0.15])

    def test_color_groups_are_learned_without_external_labels(self):
        values = np.tile(np.eye(2, dtype="f"), (4, 8, 1))
        state = torch.get_rng_state()
        model = mixture.fit(values, 42, steps=100)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        query = np.array([[[1, 0]], [[0, 1]]], "f")
        votes = mixture.fractions(model, query, np.ones((2, 1), "f"))
        self.assertNotEqual(*votes.argmax(1))
        # Multiple outputs can describe the same hue. Check separation of the two distributions.
        self.assertLess(np.minimum(*votes).sum(), 0.01)

    def test_abstain_without_reliable_regions(self):
        batch = np.zeros((2, 32, 32, 3), "B")
        with (
            patch.object(mixture.codes, "interiors", return_value=[]),
            patch.object(mixture.codes, "fit", return_value=None),
            patch.object(mixture.codes, "encode", return_value=np.zeros((1, 4, 4, 8))),
            patch.object(mixture, "membership") as membership,
        ):
            self.assertEqual(mixture.review([batch] * 3), {})
            membership.assert_not_called()


class MaterialOrientationTest(unittest.TestCase):
    def test_all_quarter_turns_use_same_input_and_reverse_masks(self):
        for h, w in ((9, 14), (12, 11), (9, 9)):
            with self.subTest(shape=(h, w)):
                images = np.zeros((3, h, w, 3), "B")
                images[:, :, :2] = 255
                images[1, 2, 3] = 96
                # Opposing validation and test brightness should never change the frame.
                original = [images, 255 - images, 255 - images[:1]]
                mask = np.zeros((h, w), bool)
                mask[1:4, 2:4] = True

                def review(batches, *, weighted, confirm, original=original, mask=mask):
                    self.assertTrue(confirm)
                    self.assertTrue(weighted)
                    for a, b in zip(batches, original, strict=True):
                        np.testing.assert_array_equal(a, b)
                    return {(0, 1): mask}

                with patch.object(mixture, "review", side_effect=review):
                    for turns in range(4):
                        data = [np.rot90(a, turns, axes=(1, 2)) for a in original]
                        self.assertEqual(mixture.orientation(data[0]), (-turns) % 4)
                        proposals = mixture.aligned_review(data)
                        np.testing.assert_array_equal(
                            proposals[(0, 1)], np.rot90(mask, turns)
                        )

    def test_no_arbitrary_direction_for_ties(self):
        train = np.zeros((2, 5, 5, 3), "B")
        train[:, 0, 0] = 255
        with patch.object(mixture, "review") as review:
            self.assertIsNone(mixture.orientation(train))
            self.assertEqual(mixture.aligned_review([train] * 3), {})
            review.assert_not_called()

    def test_odd_center_line_does_not_decide_orientation(self):
        train = np.zeros((3, 7, 9, 3), "B")
        train[:, :, 4] = 255
        self.assertIsNone(mixture.orientation(train))
        train[:, -1, 3:6] = 255
        self.assertEqual(mixture.orientation(train), 3)

    def test_same_group_must_be_missing_in_both_areas(self):
        images = [np.zeros((3, 32, 32, 3), "B")] * 3
        colors = [np.zeros((3, 8, 8, 2), "f")] * 3
        region = np.zeros((4, 4), bool)
        region[1:3, 1:3] = True
        core = np.array([[True, False], [True, False], [False, True]])
        context = np.array([[False, True], [False, False], [False, True]])
        probs = np.ones((3, 4, 4, 1), "f")
        with (
            patch.object(mixture.codes, "fit", return_value=None),
            patch.object(mixture.codes, "encode", return_value=probs),
            patch.object(mixture.codes, "interiors", return_value=[(region, 0)]),
            patch.object(mixture, "membership", return_value=probs),
            patch.object(mixture, "fit", return_value=None),
            patch.object(mixture, "shortages", side_effect=[core, context]) as check,
        ):
            result = mixture.inspect(images, colors, 42, confirm=True)
        self.assertEqual(set(result), {2})
        self.assertGreater(
            check.call_args_list[1].args[4].sum(), check.call_args_list[0].args[4].sum()
        )
