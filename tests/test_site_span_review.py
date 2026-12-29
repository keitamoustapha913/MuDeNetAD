import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np
import torch

from normal_parts import site_span_review as span


class SpanReviewTest(unittest.TestCase):
    def setUp(self):
        self.image = np.full((300, 400, 3), 40, "B")
        self.scale = 20
        self.centers = np.array([[80, 80], [80, 210]])
        self.pairs = np.array([[[67, 80], [186, 80]], [[67, 210], [242, 210]]], float)
        for start, end in self.pairs:
            cv.line(
                self.image,
                tuple(start.astype(int)),
                tuple(end.astype(int)),
                (180,) * 3,
                14,
            )
            cv.circle(
                self.image, tuple((start + [13, 0]).astype(int)), 15, (230,) * 3, -1
            )
        self.samples = span.aligned([self.image], self.pairs[None], self.scale)

    def test_full_span_search_recovers_rotated_directions(self):
        image = cv.rotate(self.image, cv.ROTATE_90_CLOCKWISE)
        points = np.column_stack([299 - self.centers[:, 1], self.centers[:, 0]])
        scores, angles, views = span.search(
            image, points, self.scale, self.samples[0].astype("f")
        )
        np.testing.assert_array_equal(scores.argmax(1), [0, 1])
        np.testing.assert_array_equal(angles[[0, 1], [0, 1]], [90, 90])
        np.testing.assert_allclose(views, self.samples[0], atol=1)

    def test_training_repeatability_and_rng(self):
        state = torch.random.get_rng_state()

        def infer():
            net = span.fit(self.samples, [58, 86], 7, steps=3)
            return span.predict(net, self.samples)

        a = infer()
        self.assertEqual(a.shape, (1, 2, 106))
        np.testing.assert_allclose(a, infer())
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))

    def test_residual_excludes_expected_parts_and_finds_extra_texture(self):
        grid = np.zeros((2, 49, 106, 2))
        grid[:, 24, 5] = self.centers
        region = np.ones(self.image.shape[:2], bool)
        estimate = (np.eye(2), np.zeros((2, 2)), None)

        def check():
            return span.residual(
                self.image,
                (None, None, grid),
                np.zeros((1, 3)),
                estimate,
                [58, 86],
                region,
                self.scale,
                24,
            )

        self.assertEqual(check(), (0, None))
        self.image[122:152, 262:292:2] = 220
        area, mask = check()
        self.assertGreater(area, 600)
        self.assertTrue(mask[135, 275])
        self.assertFalse(mask[80, 150])

    def test_degenerate_span_classes_decline(self):
        pairs = np.repeat(self.pairs[None, :1], 2, axis=1)
        self.assertIsNone(
            span.train_review(
                [],
                pairs,
                (None, None, None, self.scale, []),
                [self.image],
                [],
                (None, None, 10, None, None),
                7,
            )
        )

    def test_only_confirmed_lengths_can_clear_previous_alarms(self):
        points = np.array([[[30.0, 55.0, 0.9], [80.0, 50.0, 0.1]]])
        result = ([points] * 3, 0.5, 10, None, None)
        detector = (None, None, None, self.scale, [np.ones((10, 20))] * 2)
        record = (np.array([2.0, 2.0, 0.2]), None, np.zeros((2, 49, 106, 2)))
        prior = np.ones(self.image.shape[:2], bool)

        def occupancy(ends):
            return np.float32(
                np.arange(106)[None, None, :] < np.array(ends)[None, :, None]
            )

        normal = occupancy([58, 86])
        with (
            patch.object(span, "fit"),
            patch.object(span, "search", return_value=(None, None, self.samples)),
            patch.object(
                span,
                "predict",
                side_effect=[normal, normal, occupancy([58, 58]), normal, normal],
            ),
            patch.object(
                span,
                "residual",
                side_effect=[(10, None), (10, None), (0, None), (900, prior)],
            ),
        ):
            review = span.train_review(
                [self.image],
                self.pairs[None],
                detector,
                self.image[None],
                [record],
                result,
                42,
            )
            self.assertFalse(review(0, self.image, record, prior).any())
            self.assertIs(review(0, self.image, record, prior), prior)
            third = (np.array([2.0, 2.0, 1.0]), *record[1:])
            self.assertIs(review(0, self.image, third, prior), prior)
            self.assertIs(review(0, self.image, record, ~prior), prior)
            points[0, -1, 2] = 0.8
            self.assertIs(review(0, self.image, record, prior), prior)
