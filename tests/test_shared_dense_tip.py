import unittest

import numpy as np

from normal_parts import shared_dense_tip as tip


class TipTests(unittest.TestCase):
    def setUp(self):
        self.rows = np.zeros((4, 2, 7))
        self.rows[:, :, 0:2] = 1
        self.rows[:, :, 3:5] = 20
        self.rows[:, 1, 4] = 65
        self.rows[:, :, 6] = 14
        self.sizes = np.array([57, 83])

    def test_strip_follows_the_predicted_axis(self):
        images = np.broadcast_to(np.arange(160, dtype=np.uint8), (4, 160, 160))
        fields = tip.strips(images, self.rows, np.tile([0, 90], (4, 1)), 14, 83)
        self.assertEqual(fields.shape, (4, 2, 29, 106))
        self.assertEqual(fields[0, 0, 14, 22], 30)
        self.assertEqual(fields[0, 1, 14, 22], 20)

    def test_sliding_predictions_move_with_local_patch(self):
        x = np.zeros((4, 2, 29, 106), dtype=np.uint8)
        x[:, :, :, 38:54] = 190
        model, d = tip.train(x, self.sizes, 14, 7, steps=2)
        scores = tip.predict(model, x)
        self.assertEqual(len(d), scores.shape[-1])
        self.assertEqual(d[0], -5)
        np.testing.assert_allclose(
            scores[:, :, :-6],
            tip.predict(model, np.roll(x, 6, -1))[:, :, 6:],
            atol=1e-6,
        )

    def test_weak_evidence_only_fills_empty_predictions(self):
        old = [np.zeros((220, 320), bool) for _ in range(3)]
        old[1][0, 0] = True
        margins = np.array([[-2, -2], [-1, -3], [-1, -3], [2, -3]])
        outputs = dict(
            tip.review(
                self.rows,
                np.zeros((4, 2)),
                np.full((4, 2), 34),
                np.ones((4, 2), bool),
                margins,
                1,
                self.sizes,
                14,
                old,
            )
        )
        self.assertFalse(outputs["strict"][0].any())
        self.assertTrue(outputs["pair"][0].any())
        self.assertIs(outputs["pair"][1], old[1])
        self.assertGreater(outputs["pair"][2].sum(), outputs["single"][2].sum())
        self.assertFalse(old[2].any())

    def test_require_two_heads_and_exceed_healthy_limit(self):
        self.rows[1, 1, 0] = -1
        old = [np.zeros((220, 320), bool) for _ in range(3)]
        outputs = dict(
            tip.review(
                self.rows,
                np.zeros((4, 2)),
                np.full((4, 2), 34),
                np.ones((4, 2), bool),
                np.array([[2, 2], [3, 3], [2, 2], [1, 1]]),
                1,
                self.sizes,
                14,
                old,
            )
        )
        self.assertFalse(any(m.any() for m in outputs["pair"]))

    def test_only_ambiguous_companions_get_second_opinion(self):
        old = [np.zeros((220, 320), bool) for _ in range(3)]
        lengths = np.array([[50, 76], [34, 64], [34, 76], [34, 64]])
        self.rows[1:3, 1, 2] = 1
        self.rows[3, 1, 2] = -1
        outputs = dict(
            tip.review(
                self.rows,
                np.zeros((4, 2)),
                lengths,
                lengths < 42,
                np.array([[0, 0], [1, 0], [1, 0], [1, 0]]),
                1,
                self.sizes,
                14,
                old,
            )
        )
        self.assertGreater(outputs["companion"][0].sum(), outputs["pair"][0].sum())
        for i in [1, 2]:
            np.testing.assert_array_equal(outputs["companion"][i], outputs["pair"][i])
