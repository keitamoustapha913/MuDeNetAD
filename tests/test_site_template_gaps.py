import unittest
from unittest.mock import patch

import numpy as np

from normal_parts import site_template_gaps as gaps


class TemplateGapsTest(unittest.TestCase):
    def test_native_centers_keep_scores_and_xy_order(self):
        image = np.zeros((384, 768, 3), "B")
        rows = np.array([[10.0, 11.0, 0.8], [12.0, 20.0, 0.5]])
        with patch.object(gaps.template, "locate", return_value=rows):
            points = gaps.locate(image, None, 1)
        np.testing.assert_allclose(points, [[0.8, 31, 22.5], [0.5, 37, 40.5]])
        self.assertEqual(gaps.profiles(image, points, 25).shape, (1, 28, 128))

    def test_large_warning_preserved(self):
        model = gaps.Model(None, 4, 20, ())
        self.assertIsNone(gaps.propose(model, None, 1601))

    def test_no_pattern_or_no_validation(self):
        self.assertIsNone(gaps.fit([None], []))
        with patch.object(gaps.template, "template", return_value=None):
            self.assertIsNone(gaps.fit([None], [None], group=object()))
