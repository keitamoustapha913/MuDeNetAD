import unittest

import numpy as np
import torch

from surface_peers import Peers, dataset, inspect, learn, responses
from surface_peers_report import audit


class PeerTests(unittest.TestCase):
    def setUp(self):
        self.tiles = np.random.default_rng(42).integers(
            0, 255, (10, 48, 48, 3), dtype="B"
        )
        self.owners = np.arange(10) // 2
        self.bank = Peers(self.tiles, self.owners)

    def test_self_exclusion_and_rotation(self):
        ids = self.bank.match(self.tiles, self.owners)
        self.assertFalse((self.bank.owners[ids] == self.owners[:, None]).any())
        query = np.rot90(self.tiles[:1], 1, (1, 2))
        idx = self.bank.match(query, [-1], 1)
        np.testing.assert_array_equal(self.bank.tiles[idx[:, 0]], query)
        with self.assertRaises(ValueError):
            self.bank.match(query, [])

    def test_control_does_not_change_peer_channels(self):
        data = dataset(self.bank, self.tiles, self.owners, 7)
        before = data[0].clone()
        net = learn(data, 42, False, steps=2)
        original = responses(net, data[0])
        torch.testing.assert_close(before, data[0])
        before[:, 7:] += 1
        np.testing.assert_allclose(responses(net, before), original)

    def test_no_candidate_and_strict_threshold(self):
        value, mask = inspect([], [], (96, 96), 24, 0)
        self.assertEqual(value, 0)
        self.assertFalse(mask.any())
        a = np.zeros((48, 48), "f")
        a[19:24, 19:24] = 1
        for threshold, active in [(1, False), (0.5, True)]:
            v, m = inspect([a], [(48, 48)], (96, 96), 24, threshold)
            self.assertEqual(v, 1)
            self.assertEqual(m.any(), active)
            self.assertFalse(m[:24].any())

    def test_audit_rejects_unpaired_counts(self):
        row = [0.4, [4, 0, 0], [4, 2, 4]]
        data = ["demo", 42, [10, 20, 5, [0.5, 0.5], {"x": [row, row]}]]
        self.assertEqual(next(audit(data, {"x": 4}))[5], 1)
        row[1] = [4, 1, 1]
        with self.assertRaises(ValueError):
            list(audit(data, {"x": 4}))

    def test_existing_warning_bypasses_review(self):
        from surface_peers_live import PeerReview

        model = PeerReview(None, None, None)
        prior = np.eye(5, dtype=bool)
        self.assertIs(model.predict(None, prior), prior)

    def test_live_counts_and_replay(self):
        from surface_peers_live_report import checked

        direct = ["demo", 42, [1, 0.5, 0.4, {"a": [[3, 2, 2], [3, 0, 0]]}]]
        item = [0.6, [3, 2, 2], [3, 3, 3]]
        before = ["demo", 42, [10, 20, 5, [0.5, 0.5], {"a": [item, item]}]]
        self.assertEqual(
            list(checked(direct, {"a": 3}, before)),
            [(42, 0, 0, {"a": 80.0}), (42, 1, 0, {})],
        )
        direct[2][-1]["a"][0][1] = 1
        with self.assertRaises(ValueError):
            list(checked(direct, {"a": 3}, before))
