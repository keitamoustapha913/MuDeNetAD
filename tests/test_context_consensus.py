import unittest
from unittest.mock import patch

import numpy as np

from context_consensus import evidence, regions


class ConsensusTest(unittest.TestCase):
    def test_vote_is_local_to_connected_region(self):
        masks = np.zeros((4, 4, 8), bool)
        masks[0, 0, :3] = True
        masks[1, 0, 1] = True
        masks[:, 2, 5] = True
        masks[3, 3, 0] = True
        found = sorted((vote, int(area.sum())) for area, vote in regions(masks))
        self.assertEqual(found, [(2, 3), (4, 1)])

    def test_no_shared_pixels(self):
        masks = np.eye(4, dtype=bool).reshape(4, 2, 2)
        self.assertEqual(list(regions(masks)), [])

    def test_average_before_calibration(self):
        # Independent healthy peaks, but consistent surprise on the test photo.
        def sample(model, bank, y, x):
            field = np.zeros((len(bank), 2, 4))
            if len(bank) == 2:
                field[model, 0, 2] = 4
            else:
                field[0, 0, 2] = 3
            return field

        with patch("context_consensus.measure", side_effect=sample):
            z = evidence([0, 1], np.zeros(2), np.zeros(1), np.ones((1, 2), bool))
        np.testing.assert_allclose(z, [0.75, 0.75, 1.5, 1.5, 1.5])

    def test_require_second_photo_warning(self):
        from unittest.mock import Mock

        from context_consensus import predict

        image = np.zeros((3, 3, 3))
        prior = np.zeros((3, 3), bool)
        mask = np.eye(3, dtype=bool)
        a, b = Mock(), Mock()
        a.inspect.return_value = (None, [(3, 2, [2, 1.1, 0.9, 0.9], mask)])
        b.inspect.return_value = (None, [(4, 2, [1, 1, 1, 2], ~mask)])
        self.assertIs(predict((a, b), image, prior), prior)
        b.inspect.return_value = (None, [(4, 2, [1, 2, 1, 2], ~mask)])
        np.testing.assert_array_equal(predict((a, b), image, prior), mask)
        self.assertIs(predict((a, b), image, mask), mask)

    def test_replay(self):
        from context_consensus_report import combined_tables, data, paired

        archive = data()
        prior = combined_tables()
        for i in (0, 1):
            stats = paired(prior, archive, i)
            s = stats["all"]["structural_anomalies"]
            self.assertEqual(
                (s["overlap"], s["healthy_alarms"], stats["passed"]), (419, 0, 15)
            )

    def test_new_seeds(self):
        from context_consensus_report import combined_tables, data, paired

        archive = data(fresh=True)
        prior = combined_tables()
        for i in (0, 1):
            stats = paired(prior, archive, i)
            s = stats["all"]["structural_anomalies"]
            self.assertEqual(
                (s["overlap"], s["healthy_alarms"], stats["passed"]), (418, 1, 14)
            )
