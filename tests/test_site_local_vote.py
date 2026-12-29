import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from normal_parts import site_local_vote as vote


class LocalVoteTest(unittest.TestCase):
    def test_teacher_enforces_normal_count(self):
        mix = SimpleNamespace(
            crowd=SimpleNamespace(radius=10),
            center=0,
            scale=1,
            net=torch.nn.Identity(),
            expected=2,
        )
        with patch.object(
            vote, "interiorvec", return_value=np.array([[-2], [-1], [-3]])
        ):
            labels = vote.labels(mix, [None], np.zeros((1, 3, 3)))
        np.testing.assert_array_equal(labels, [[True, True, False]])

    def test_patch_votes_generalize_to_permuted_parts(self):
        y = np.tile([[False, True]], (12, 1))
        x = np.broadcast_to(y[:, :, None, None], (12, 2, 20, 3)).astype("f")
        state = torch.get_rng_state()
        net = vote.fit(x, y, 7)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        np.testing.assert_array_equal(vote.identity(net, x[:, ::-1].copy()), y[:, ::-1])

    def test_type_specific_memory_rejects_otherwise_familiar_appearance(self):
        train = np.array([[[[0.0], [0.1]], [[1.0], [1.1]]]], "f")
        query = train[:, ::-1].copy()
        ids = [np.array([[False, True]])] * 3
        plain, typed = vote.distances(train, query, query, ids, 42)
        self.assertAlmostEqual(plain[1].max(), 0)
        self.assertGreater(typed[1].min(), 1)

    def test_localize_only_the_most_unusual_component(self):
        points = np.array([[80, 80], [240, 80]])
        coords = vote.positions(points[None], 64)[0]
        scores = np.zeros(coords.shape[:2], "f")
        scores[1, :8] = 3
        whole, local, selected = vote.masks(points, 64, scores, 1, (160, 320))
        self.assertTrue(whole[80, 240])
        self.assertLess(local.sum(), whole.sum())
        self.assertGreater(local.sum(), 0)
        self.assertFalse(local[:, :160].any())
        np.testing.assert_array_equal(local, selected)
        self.assertFalse(vote.masks(points, 64, scores, 3, (160, 320))[2].any())

    def test_no_assortment_keeps_original(self):
        rows = [(True, False, 0, 0, 0)]
        result = vote.extend(None, {42: {"rough": rows}}, {})
        for key in vote.METHODS:
            self.assertEqual(result[42][key], rows)
