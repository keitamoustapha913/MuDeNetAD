import unittest

import numpy as np

from normal_parts.layer_extent import Layer, boundary, fit, geometry
from normal_parts.layer_extent_results import select


class ExtentTest(unittest.TestCase):
    def test_interior_occlusion(self):
        scores = np.ones((80, 12))
        scores[:37] = -1
        scores[10:30] = 5
        valid = np.ones_like(scores, bool)
        valid[10:30] = False
        self.assertEqual(boundary(scores, valid), 37)

    def test_empty_and_full(self):
        scores = np.ones((40, 10))
        self.assertEqual(boundary(scores, scores > 0), 0)
        self.assertEqual(boundary(-scores, scores > 0), 40)

    def test_axes_and_direction(self):
        body = np.zeros((100, 60))
        body[5:95, 10:50] = 1
        region = np.zeros_like(body, bool)
        region[30:90, 13:47] = True
        for turns in range(4):
            m = Layer()
            m.axis, m.reverse, full, start = geometry(
                np.rot90(body, turns), np.rot90(region, turns)
            )
            self.assertEqual(start, 30)
            np.testing.assert_array_equal(m.orient(np.rot90(body, turns)), full)

    def test_abstain_without_exterior(self):
        body = np.ones((100, 60))
        self.assertIsNone(geometry(body, body > 0))
        self.assertIsNone(Layer.learn(None, None, None, 42))

    def test_precedence(self):
        opts = {"surface": 1, "change": 2}
        self.assertIsNone(select("surface+change", opts, {"clear": 1}, {"conflict": 1}))
        self.assertEqual(select("surface+change", opts, {}, {}), 2)
        self.assertEqual(select("surface", opts, {}, {"drift": 1}), 1)
        self.assertIsNone(select("surface", opts, {}, {}))

    def test_neural_color_order(self):
        import torch

        x = np.array([[190, 100, 20], [20, 110, 190]], dtype="uint8")
        net = fit([x[:1], x[1:]], 7)
        logits = net(torch.tensor(x).float() / 127.5 - 1)
        self.assertLess(float(logits[0].detach()), 0)
        self.assertGreater(float(logits[1].detach()), 0)

    def test_mask_maps_to_original_coordinates(self):
        from unittest.mock import Mock, patch

        body = np.zeros((100, 60))
        body[5:95, 10:50] = 1
        region = np.zeros_like(body, bool)
        region[30:90, 13:47] = True
        wanted = np.zeros_like(region)
        wanted[30:45, 10:50] = True
        wanted[32:36, 20:30] = False
        visible = body > 0
        visible[32:36, 20:30] = False
        for turns in range(4):
            m = Layer()
            m.tracks = Mock(template=np.rot90(body, turns))
            m.axis, m.reverse, m.full, m.center = geometry(
                m.tracks.template, np.rot90(region, turns)
            )
            m.limit = 3
            m.index = np.arange(len(m.full))[:, None]
            m.measure = Mock(return_value=(45, m.orient(np.rot90(visible, turns))))
            with patch("normal_parts.layer_extent.pose", return_value=(0, 0)):
                actual = m.options(m.tracks.template)["change"]
            np.testing.assert_array_equal(actual, np.rot90(wanted, turns))

    def test_preserve_prior_warning(self):
        from unittest.mock import Mock

        from normal_parts.layer_extent import LayerInspector

        prior, model = Mock(), Mock()
        prior.predict.return_value = "prior"
        model.options.return_value = {"change": "refined"}
        inspector = LayerInspector(prior, model)
        model.tracks.options.return_value = {"clear": True}
        self.assertEqual(inspector.predict(None), "prior")
        model.tracks.options.return_value = {}
        self.assertEqual(inspector.predict(None), "refined")
        model.options.return_value = {}
        self.assertEqual(inspector.predict(None), "prior")
