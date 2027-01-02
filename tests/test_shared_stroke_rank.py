import unittest
from unittest.mock import Mock, patch

import numpy as np

from normal_parts.shared_stroke_rank import (
    Inspector,
    Ranker,
    Review,
    describe,
    evidence,
    marks,
)


class StrokeRankingTests(unittest.TestCase):
    def setUp(self):
        self.z = np.zeros((48, 48), "f")
        self.z[2:35, 10] = 2
        self.image = np.zeros((96, 96, 3), "B")

    def test_isolated_pixel_and_zero_width(self):
        self.z[40, 40] = 10
        [(coords, values)] = list(marks(self.z))
        self.assertEqual(len(coords[0]), 33)
        self.assertAlmostEqual(float(np.expm1(values[1])), 1 / 12)

    def test_side_features_survive_quarter_turn(self):
        self.image[:, 18:24] = 200
        a = describe(self.image, self.z)[0][1]
        b = describe(self.image.transpose(1, 0, 2), self.z.T)[0][1]
        np.testing.assert_allclose(a, b, atol=1e-5)
        self.assertEqual(len(a), 22)

    def test_strict_calibration(self):
        ranker = Mock()
        ranker.scores.return_value = np.array([0.0])
        cs = describe(self.image, self.z)
        limits = evidence(ranker, cs)[0]
        self.assertAlmostEqual(limits[1] / 2, limits[3])
        review = Review(None, ranker, limits)
        self.assertFalse(review.masks(cs, self.z.shape).any())
        self.assertFalse(review.masks([], self.z.shape).any())
        review.limits = limits * 0.9
        self.assertEqual(review.masks(cs, self.z.shape)[-1].sum(), 33)

    def test_never_replace_existing_warning(self):
        prior = self.z > 0
        base = Mock()
        base.predict.return_value = prior
        review = Review(None, None, None)
        self.assertIs(Inspector(base, review).predict(None), prior)
        self.assertIs(Inspector(base, None).predict(None), prior)

    def test_abstain_without_examples(self):
        self.assertIsNone(Ranker.fit([], 42))
        self.assertIsNone(Ranker.fit([(np.ones(7), 1.0)], 42))
        self.assertIsNone(Review.learn(None, [], [], [], 42))

    def test_reuse_existing_segmenter(self):
        from normal_parts.shared_filaments import Inspector as Stage

        obj = Stage(None, Mock())
        with (
            patch("normal_parts.shared_stroke_rank.Previous.learn", return_value=obj),
            patch.object(Review, "learn") as fit,
        ):
            Inspector.learn([], [], [], 42)
            self.assertIs(fit.call_args.args[0], obj.filaments.net)

    def test_reach_segmenter_through_current_inspector_chain(self):
        from normal_parts.shared_filaments import Inspector as Stage
        from normal_parts.shared_stroke_rank import Previous

        def skeleton(cls):
            if cls is Stage:
                return Stage(None, Mock())
            obj = object.__new__(cls)
            fields = cls.__dataclass_fields__
            key = "base" if "base" in fields else "previous"
            object.__setattr__(obj, key, skeleton(fields[key].type))
            return obj

        with (
            patch(
                "normal_parts.shared_stroke_rank.Previous.learn",
                return_value=skeleton(Previous),
            ),
            patch.object(Review, "learn") as fit,
        ):
            Inspector.learn([], [], [], 42)
            fit.assert_called_once()
