import unittest
from unittest.mock import Mock, patch

import numpy as np

from normal_parts import site_directed as sd


class DirectedTests(unittest.TestCase):
    def setUp(self):
        atlas = Mock(count=1, size=np.array([4.0, 12.0]))
        self.model = Mock(atlas=atlas, short=10.0, weak=20.0)
        self.check = sd.Directed(self.model, np.array([30.0, 50.0]), 1.0)
        self.im = np.zeros((80, 80, 3), "B")
        self.empty = np.zeros(self.im.shape[:2], bool)
        self.part = np.eye(80, dtype=bool)
        self.row = (12.0, 30.0, object(), self.im)

    def test_require_stationary_model_and_all_parts(self):
        self.assertIsNone(sd.Directed.learn(None, [self.im], [self.im], 7))
        self.assertIsNone(sd.Completion.from_atlas([], [], None, 42))
        for m in self.check.review(self.im, self.empty, []):
            self.assertIs(m, self.empty)

    def test_preserve_substantial_warning(self):
        out = self.check.options(self.im, self.part)
        self.model.observe.assert_not_called()
        self.assertTrue(all(m is self.part for m in out))

    def test_weak_extension_compares_straight_and_learned(self):
        self.model.extension.side_effect = [self.part, ~self.part]
        out = self.check.review(self.im, self.empty, [(12.0, 5.0, *self.row[2:])])
        self.assertIs(out[0], self.empty)
        self.assertIs(out[1], self.part)
        np.testing.assert_array_equal(out[-1], ~self.part)
        self.assertEqual(
            [x.args[-1] for x in self.model.extension.call_args_list], [False, True]
        )

    @patch.object(sd, "refine")
    @patch.object(sd, "fragment")
    def test_short_body_takes_priority(self, fragment, refine):
        self.model.atlas.missing.return_value = self.part
        refine.return_value = self.empty
        out = self.check.review(self.im, self.empty, [(4.0, 0.0, *self.row[2:])])
        self.assertIs(out[0], self.part)
        self.assertIs(out[-1], self.empty)
        fragment.assert_called_once()
        self.model.extension.assert_not_called()

    @patch.object(sd, "ends", return_value=[(34, None), (54, None)])
    @patch.object(sd, "curvature", return_value=2.1)
    @patch.object(sd, "curved_region")
    def test_curvature_when_both_ends_pass(self, curve, *_):
        curve.return_value = self.part
        out = self.check.review(self.im, self.empty, [self.row])
        self.assertIs(out[-2], self.empty)
        self.assertIs(out[-1], self.part)

    @patch.object(sd, "ends", return_value=[(35, None), (54, None)])
    @patch.object(sd, "missing_end")
    def test_select_unusual_endpoint(self, missing, _):
        missing.return_value = self.part
        out = self.check.review(self.im, self.empty, [self.row])
        self.assertIs(out[-2], self.part)
        self.assertIs(out[-1], self.part)
        self.assertEqual(missing.call_args.args[2], -1)
