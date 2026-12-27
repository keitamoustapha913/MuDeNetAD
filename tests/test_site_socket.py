import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from normal_parts.site_socket import choose, outside, proposal
from normal_parts.site_socket_results import apply


class TestSocket(unittest.TestCase):
    def setUp(self):
        self.model = SimpleNamespace(
            axis=0,
            width=2,
            depth=12,
            orient=lambda im: im,
            cut=50,
            options=lambda im: {},
        )
        self.color = [(5, 10, 8, 20), (70, 10, 8, 20)]
        self.im = np.zeros((40, 90, 3), np.uint8)

    def test_outside_follows_attachment(self):
        f = outside(self.model, (40, 90), self.color, [8, 15])
        self.assertTrue(f[8, 14])
        self.assertFalse(f[:, 45:].any())
        self.model.axis = 1
        np.testing.assert_array_equal(
            outside(self.model, (40, 90), self.color, [8, 15]), f.T
        )

    def test_matched_protects_thick_spans(self):
        with (
            patch(
                "normal_parts.site_socket.dimensions",
                return_value=([26, 26], self.color),
            ),
            patch(
                "normal_parts.site_socket.measure", return_value=(None, [14, 15], None)
            ),
            patch("normal_parts.site_socket.thickness", return_value=10),
        ):
            for limit in [9, 10]:
                kind, m, verified = proposal((self.model, (3, 9), limit), self.im)
                self.assertEqual(kind, "matched")
                self.assertFalse(m.any())
                self.assertEqual(verified, limit == 10)

    def test_damaged_color_is_not_absent_body(self):
        self.model.options = lambda im: {"end": self.im[:, :, 0] > 0}
        with patch(
            "normal_parts.site_socket.dimensions",
            return_value=([26, 26], self.color[:1]),
        ):
            self.assertFalse(proposal((self.model, (3, 9), 10), self.im)[2])

    def test_review_only_large_warnings(self):
        self.assertFalse(choose("matched", True, 8, 8))
        self.assertTrue(choose("matched", True, 9, 8))
        self.assertFalse(choose("type", False, 9, 8))
        self.assertTrue(choose("type", True, 0, 8))
        self.assertFalse(choose("missing", True, 9, 8))

    def test_replay_preserves_unverified_prediction(self):
        d = {"x": {"k": [12, 5, 7]}}
        v = {"x": {"42": [4, {"k": ["matched", False, 0, 0]}]}}
        self.assertEqual(apply(d, v, "42"), d)
