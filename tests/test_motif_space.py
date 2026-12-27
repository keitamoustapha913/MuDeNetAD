import unittest

import numpy as np

from normal_parts.motif_space import bounds, extension
from normal_parts.motif_space_results import replay


class TestMotifSpace(unittest.TestCase):
    def test_strong_inner_edges(self):
        profile = np.array([0, 10, 10, 17, 17, 17, 17, 10, 10, 0])
        self.assertEqual(bounds(profile, [4, 5, 6]), (3, 7))

    def test_missing_end(self):
        mask = np.zeros((30, 30), "uint8")
        extension(mask, np.array([15, 10]), np.array([0, 1]), 10, 19, 4)
        self.assertTrue(mask[20, 15])
        self.assertFalse(mask[12, 15])
        self.assertFalse(mask[20, 20])

    def test_scope(self):
        old = {"x": {"a": [10, 5, 80], "b": [10, 0, 0]}}
        control = {"x": {"images": {"a": [10, {}]}}}
        opts = {"free": [10, 60], "learned": [5, 8]}
        data = {"x": {"images": {"a": [10, opts]}, "area": 100}}
        self.assertEqual(replay(old, control, data, "learned")["x"]["a"], [10, 5, 8])
        control["x"]["images"]["a"][1]["short"] = [5, 80]
        self.assertEqual(replay(old, control, data, "learned")["x"]["a"], [10, 10, 60])
        data["x"]["images"].clear()
        with self.assertRaises(ValueError):
            replay(old, control, data, "learned")

    def test_match_intact_and_tied_lengths(self):
        from normal_parts.motif_space import match_lengths

        expected = np.array([115.0, 166.0])
        np.testing.assert_array_equal(
            match_lengths([82, 115], expected, 15), [166, 115]
        )
        np.testing.assert_array_equal(
            match_lengths([114, 116], expected, 15), [166, 166]
        )
        np.testing.assert_array_equal(match_lengths([115, 166], expected, 15), expected)

    def test_prediction(self):
        from unittest.mock import Mock

        from normal_parts.motif_space import SpaceInspector

        prior, partition, model = Mock(), Mock(), Mock()
        im = object()
        model.area = np.ones((10, 10), bool)
        mask = model.area.copy()
        prior.predict.return_value = mask
        model.options.return_value = {"free": "free", "matched": "local"}
        inspector = SpaceInspector(prior, partition, model)
        partition.masks.return_value = {}
        self.assertEqual(inspector.predict(im), "local")
        partition.masks.return_value = {"short": mask}
        self.assertEqual(inspector.predict(im), "free")
        mask[:5] = False
        self.assertIs(inspector.predict(im), mask)
