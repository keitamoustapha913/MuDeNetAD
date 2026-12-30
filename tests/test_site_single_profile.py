import unittest
from unittest.mock import patch

import numpy as np

from normal_parts import site_single_profile as single


class SingleProfileTest(unittest.TestCase):
    def setUp(self):
        self.image = np.zeros((70, 120, 3), "B")
        grid = np.zeros((3, 49, 100, 2))
        grid[0, 24, 5] = [20, 20]
        grid[0, 24, 85] = [100, 20]
        grid[1, 24, 5] = [100, 20]
        grid[1, 24, 85] = [20, 20]
        self.record = np.ones(3), np.array([85, 85, 85]), grid

    def test_only_unexplained_probability_counts(self):
        p = np.zeros(self.image.shape[:2], "f")
        p[20, 55] = 1
        p[50, 55] = 0.7
        mass, texture = single.evidence(
            self.image, self.record, np.zeros((2, 3)), p, np.ones_like(p, bool), 5, 4
        )
        self.assertAlmostEqual(mass, 0.7)
        self.assertEqual(texture, 0)

    def test_requires_reverse_match_and_both_low_scores(self):
        pts = np.array(
            [[[60, 60, 1], [190, 60, 1], [60, 140, 1], [190, 140, 1], [0, 0, 0]]], float
        )
        result = [pts, pts, pts], 0.5, 8, None, None
        visibility = [None], lambda image: None
        with patch.object(
            single, "evidence", return_value=np.array([5, 12])
        ) as evidence:
            review = single.fit(self.image[None], [self.record], result, 5, visibility)
            for pair in [(5, 0), (0, 12), (8, 15)]:
                evidence.return_value = np.array(pair)
                self.assertIsNone(review(0, self.image, self.record))
            evidence.return_value = np.array([4, 11])
            self.assertTrue(review(0, self.image, self.record).any())
            self.record[2][1, 24, :, 1] += 30
            self.assertIsNone(review(0, self.image, self.record))

    def test_no_calibration_when_healthy_evidence_vanishes(self):
        pts = np.array(
            [[[60, 60, 1], [190, 60, 1], [60, 140, 1], [190, 140, 1], [0, 0, 0]]], float
        )
        result = [pts, pts, pts], 0.5, 8, None, None
        prob = np.zeros((7, 12), "f")
        self.assertIsNone(
            single.fit(self.image[None], [self.record], result, 5, ([prob], None))
        )

    def test_learned_review_ignores_second_direction_but_checks_texture(self):
        pts = np.array(
            [[[60, 60, 1], [190, 60, 1], [60, 140, 1], [190, 140, 1], [0, 0, 0]]], float
        )
        result = [pts, pts, pts], 0.5, 8, None, None
        self.record[2][1, 24, :, 1] += 30
        with patch.object(single, "evidence", return_value=np.array([0, 12])):
            review = single.fit(
                self.image[None],
                [self.record],
                result,
                5,
                ([None], lambda im: True),
                missing=lambda probability, record: probability,
            )
        with patch.object(single.site_pair_support, "residual", side_effect=[11, 12]):
            self.assertTrue(review(0, self.image, self.record).any())
            self.assertIsNone(review(0, self.image, self.record))
