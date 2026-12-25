import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from normal_parts.periodic_probe import check_texture, response


class TestPeriodicProbe(unittest.TestCase):
    def test_no_proposal_without_detail_or_interior(self):
        image = np.full((160, 160, 3), 100, "uint8")
        for size, limit in [(64, 150), (160, 90), (160, 150)]:
            self.assertEqual(response(image, (0, 0, size, size), limit), (0, None))

    def test_localizes_dim_repetition_in_either_orientation(self):
        image = np.full((192, 192, 3), 60, "uint8")
        image[48:144, 56:136] = np.uint8(70 + 20 * np.cos(np.arange(80) * np.pi / 3))[
            None, :, None
        ]
        for im in (image, image.transpose(1, 0, 2).copy()):
            score, mask = response(im, (0, 0, 192, 192), 130)
            self.assertGreater(score, 0)
            self.assertTrue(mask[96, 96])
            self.assertFalse(mask[15, 15])
            self.assertLess(response(im, (0, 0, 192, 192), 65)[0], score * 0.01)

    @patch("normal_parts.periodic_probe.response")
    @patch("normal_parts.periodic_probe.read")
    def test_texture_audit_counts_only_inside_proposed_region(self, read, proposal):
        read.return_value = np.zeros((20, 30, 3), "uint8")
        mask = np.zeros((20, 30), bool)
        mask[:10, :10] = True
        proposal.return_value = 5, mask
        net = Mock()
        raw = np.ones((20, 30), "f")
        raw[:6] = -1
        net.raw.return_value = raw
        output = check_texture(Path("example"), (0, 0, 30, 20), 100, ["group/000"], net)
        self.assertEqual(output, {"group/000": {"area": 100, "supported": 40}})
