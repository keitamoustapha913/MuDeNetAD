import unittest

import numpy as np
import torch

from normal_parts.role_endpoint import extent, learn, move, pixel, proposals, spans
from normal_parts.role_endpoint_results import changes


class TestEndpoint(unittest.TestCase):
    def test_horizontal_and_vertical_translation(self):
        field = np.zeros((40, 90))
        field[19:22, 10:71] = 3
        mask = np.zeros_like(field, dtype=bool)
        mask[16:25, 46:55] = True
        a = np.array([50, 20])
        b = np.array([[10, 20]])
        direct, inset = proposals(lambda _: field, None, a, b, mask)
        np.testing.assert_array_equal(direct, move(mask, [20, 0]))
        np.testing.assert_array_equal(inset, move(mask, [19, 0]))
        for x, y in zip(
            (direct, inset),
            proposals(lambda _: field.T, None, a[::-1], b[:, ::-1], mask.T),
            strict=True,
        ):
            np.testing.assert_array_equal(x.T, y)

    def test_no_span_preserves_mask(self):
        field = np.zeros((40, 90))
        field[18:23, 10:20] = 2
        mask = np.eye(40, 90, dtype=bool)
        for option in proposals(
            lambda _: field, None, np.array([60, 20]), np.array([[10, 20]]), mask
        ):
            self.assertIs(option, mask)
        self.assertIsNone(extent(field * 0, np.array([1, 0])))
        self.assertFalse(spans([0, 5], 2, 2))
        self.assertIsNone(learn(None, None, None, [(None, None, 0.5)], 7))

    def test_clipping_without_wrap(self):
        mask = np.eye(4, dtype=bool)
        self.assertEqual(move(mask, [-2, 1]).sum(), 1)

    def test_learn_color_without_changing_random_state(self):
        images = np.zeros((6, 32, 32, 3), dtype="B")
        images[:, 6:26, 6:26, 0] = 200
        state = torch.get_rng_state()
        score = pixel(images, 42)(images[0])
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        self.assertGreater(score[12, 12], score[0, 0])

    def test_audit_rejects_larger_mask_or_changed_alarm(self):
        names = [
            "nearest_travel",
            "mean_field",
            "context_field",
            "endpoint",
            "inset_endpoint",
        ]

        def make(keys):
            return {
                "p": {
                    "limits": dict.fromkeys(keys, 0.2),
                    "images": {"i": [10, {n: [5, 9, 0.1] for n in keys}]},
                }
            }

        current = make(names)
        current["p"]["explained"] = [0.7]
        motion = make(names[:1])
        context = {"p": {"explained": [0.7], "changes": {}}}
        mask = current["p"]["images"]["i"][1]["endpoint"]
        mask[0] = 6
        self.assertEqual(changes(current, motion, context)["p"]["i"], [[6, 9], [5, 9]])
        for bad in ([6, 10, 0.1], [6, 9, 0.21]):
            mask[:] = bad
            with self.assertRaises(ValueError):
                changes(current, motion, context)
