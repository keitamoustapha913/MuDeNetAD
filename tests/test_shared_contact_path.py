import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch

from normal_parts.shared_contact_path import (
    Contact,
    Inspector,
    View,
    between,
    bridge,
    revise_sizes,
    scores,
    terminal,
    train,
)


class ContactTest(unittest.TestCase):
    def setUp(self):
        self.shape = (120, 200)
        self.blank = np.zeros(self.shape, bool)
        self.port = np.array([[-4, -2], [4, -2], [4, 2], [-4, 2]])
        self.view = View(
            np.array([[30, 60, 40, 60, 0], [170, 60, 40, 60, 0]], float),
            np.array([-6, 6]),
            np.zeros((120, 100), bool),
            (50, 150),
            np.array([180, 80, 40]),
            np.ones((2, 36), "f"),
            [],
        )
        self.model = Mock(turn=0, width=40, thick=6, upper=8, floor=30, extreme=0.4)
        self.check = Contact(self.model, self.port, None, {}, 4, 100, None)

    def test_existing_warning_in_housing(self):
        prior = self.blank.copy()
        prior[50:70, 15:45] = True
        self.assertFalse(between(prior, (50, 150)))
        self.assertTrue(between(self.blank, (50, 150)))
        self.model.options.return_value = {"pair": self.blank}
        with patch("normal_parts.shared_contact_path.observe", return_value=self.view):
            result = self.check.options(self.blank, prior)
        self.assertIs(result["joint"], prior)
        self.assertIs(result["unchecked"], self.blank)

    def test_project_other_side(self):
        mask = bridge(self.shape, self.view, 1, 13, self.model, self.port)
        self.assertTrue(mask[54, 170])
        self.assertTrue(mask[54, 140])
        self.assertFalse(mask[66, 170])
        self.assertFalse(mask[:, 0:100].any())

    def test_sizes_aligned_by_connection(self):
        self.view.material[60, :] = True
        mask = revise_sizes(
            self.view, np.array([[60, 0], [40, 0]]), self.port, 40, 6, self.shape
        )
        for col in (30, 170):
            self.assertTrue(mask[35, col])
            self.assertTrue(mask[85, col])
            self.assertFalse(mask[45, col])
        self.assertTrue(mask[60, 100])

    def test_two_distinct_runs_and_plausible_width(self):
        self.model.options.return_value = {"extra": ~self.blank}
        with patch("normal_parts.shared_contact_path.observe", return_value=self.view):
            for segments, expected in [
                ([(5, 17)], False),
                ([(5, 11), (20, 26)], True),
                ([(5, 16), (20, 31)], False),
            ]:
                self.view.material.fill(False)
                for a, b in segments:
                    self.view.material[a:b] = True
                self.assertEqual(
                    self.check.options(self.blank, self.blank)["joint"].any(), expected
                )

    def test_terminal_from_color_association(self):
        views = []
        for i in range(10):
            color = np.array([i * 10, 50, 20])
            patch = np.zeros((21, 41, 3), "B")
            patch[8:13, 16:25] = color
            views.append(SimpleNamespace(color=color, patch=[patch]))
        np.testing.assert_array_equal(terminal(views), self.port)
        for v in views:
            v.patch[0].fill(0)
        self.assertIsNone(terminal(views))

    def test_fallback(self):
        base = Mock()
        base.predict.return_value = self.blank
        self.assertIs(Inspector(base, None).predict(None), self.blank)

    def test_artificial_gap(self):
        initial = torch.get_num_threads()
        try:
            torch.set_num_threads(1)
            profiles = np.ones((10, 36), "f")
            net = train(profiles, 6, 42)
            profiles[0, 2:14] = 0
            for values in scores(net, profiles, 6).values():
                self.assertGreater(values[0].max(), values[1:].max())
        finally:
            torch.set_num_threads(initial)
