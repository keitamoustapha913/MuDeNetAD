import unittest
from unittest.mock import Mock, patch

import cv2 as cv
import numpy as np
import torch

from normal_parts.portion import Portion, inventory, positions


class TestPortion(unittest.TestCase):
    def test_positions_follow_image(self):
        im = np.zeros((160, 60, 3), "uint8")
        for y in (30, 80, 130):
            cv.circle(im, (30, y), 19, (20, 30, 190), -1)
        mask = np.zeros(im.shape[:2], bool)
        mask[6:154, 6:54] = True
        for k in range(4):
            parts = positions(np.rot90(mask, k), [np.rot90(im, k)], 100)
            self.assertEqual(len(parts), 3)
            np.testing.assert_array_equal(np.sum(parts, 0), np.rot90(mask, k))

    def test_no_repetition(self):
        im = np.zeros((55, 65, 3), "uint8")
        self.assertEqual(positions(np.ones(im.shape[:2], bool), [im], 100), [])

    def test_learn_inventory_without_type_labels(self):
        x = np.tile(np.array([[[-1.0], [-1.0], [1.0]]], dtype="f"), (30, 1, 1))
        for i in range(len(x)):
            x[i] = np.roll(x[i], i, axis=0)
        net = inventory(x, 42)
        p = net(torch.tensor(x)).detach().numpy()
        self.assertGreater(float(p.max() - p.min()), 0.9)
        np.testing.assert_allclose(p.sum(1), np.round(p.sum(1)), atol=0.05)

    def model(self):
        m = Portion()
        m.slots = list(np.eye(3, dtype=bool))
        m.level = 100
        m.count = 1
        m.low = np.ones(3) * 0.5
        m.net = None
        return m

    def test_mark_only_overrepresented_slots(self):
        m = self.model()
        m.prob = Mock(return_value=np.array([0.99, 0.98, 0.01]))
        with patch("normal_parts.portion.describe", return_value=np.ones((3, 1))):
            mask = m.options(None)["type"]
        np.testing.assert_array_equal(mask, [True, True, False])

    def test_empty_slots_do_not_vote(self):
        m = self.model()
        m.prob = Mock(return_value=np.array([0.99, 0.98, 0.01]))
        with patch(
            "normal_parts.portion.describe",
            return_value=np.array([[0.0], [1.0], [1.0]]),
        ):
            opts = m.options(None)
        self.assertNotIn("type", opts)
        np.testing.assert_array_equal(opts["empty"], [True, False, False])

    def test_preserve_other_region(self):
        from normal_parts.intruder import IntruderInspector

        prior, model, part = Mock(), Mock(), Mock()
        prior.predict.return_value = np.array([True, False])
        part.region = np.array([False, True])
        model.base.options.return_value = ({}, {"core_1": prior.predict.return_value})
        inspector = IntruderInspector(prior, model, [part])
        np.testing.assert_array_equal(inspector.predict(None), [True, False])
        model.options.assert_not_called()

    def test_material_precedes_count(self):
        from normal_parts.intruder import IntruderInspector

        prior, model, part = Mock(), Mock(), Mock()
        prior.predict.return_value = np.array([True, True])
        part.region = prior.predict.return_value
        part.options.return_value = {"type": np.array([True, True])}
        model.base.options.return_value = ({}, {"core_1": prior.predict.return_value})
        model.options.return_value = {"local_max_2": np.array([True, False])}
        inspector = IntruderInspector(prior, model, [part])
        np.testing.assert_array_equal(inspector.predict(None), [True, False])

    def test_abstain_without_compartments(self):
        from normal_parts.intruder import IntruderInspector

        prior = Mock()
        prior.predict.return_value = np.zeros((5, 5), bool)
        m = IntruderInspector.learn(prior, None, None, None, 7)
        self.assertIs(m.predict(None), prior.predict.return_value)
