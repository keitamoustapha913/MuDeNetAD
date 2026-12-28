import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch

from normal_parts import site_span_presence as presence


class PresenceTests(unittest.TestCase):
    def test_second_and_third_ranks_can_come_from_different_candidates(self):
        observations = [
            (None, (np.array([9, 8, 2]),)),
            (None, (np.array([8, 6, 4]),)),
        ]
        with patch.object(presence, "rank", return_value=(None, np.array([1, 5]))):
            x = presence.evidence(Mock(), observations)
        np.testing.assert_array_equal(x, [[7, 5], [3, 1]])

    def test_healthy_second_scores_do_not_cross_absence_limit(self):
        pairs = np.random.default_rng(42).normal(size=(60, 2, 2)).astype("f")
        pairs[:, 0] += 3
        state = torch.get_rng_state()
        detector = presence.Presence.fit(pairs, 7)
        x = torch.from_numpy((pairs - detector.center) / detector.scale)
        scores = detector.net(x).detach().numpy()
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        self.assertTrue((scores[:, 0] >= detector.absent).all())
        self.assertGreater(scores[:, 0].mean(), scores[:, 1].mean())

    def review(self, score, broad, lengths):
        net = Mock(return_value=torch.tensor(score))
        model = presence.Presence(net, np.zeros(2), np.ones(2), -4)
        span = SimpleNamespace(limits=(np.array([40, 60]), 5, 1), dense=[None])
        inventory = SimpleNamespace(span=span, counter=None, space=Mock())
        previous = np.ones((5, 9), bool)
        inventory.space.predict.return_value = (None, ~previous)
        records = [(None, (None, np.array(row))) for row in lengths]
        with (
            patch.object(presence, "views", return_value=records),
            patch.object(presence, "evidence", return_value=np.zeros((2, 2))),
            patch.object(
                presence.extent_dense,
                "outline",
                side_effect=lambda shape, *a, **kw: np.eye(*shape, dtype=bool),
            ),
        ):
            return model.review(None, inventory, broad, previous)

    def test_require_every_view_to_show_unfamiliar_length(self):
        self.assertTrue(self.review(3.0, True, [[40, 25]] * 3 + [[40, 60]]).all())
        local = self.review(3.0, True, [[40, 25]] * 4)
        self.assertEqual(local.shape, (5, 9))
        self.assertTrue(local.any())
        self.assertFalse(local.all())

    def test_uncertain_presence_keeps_original_warning(self):
        self.assertTrue(self.review(-1.0, True, [[40, 25]] * 4).all())
        self.assertTrue(self.review(-4.0, False, []).all())
        self.assertFalse(self.review(-5.0, False, []).any())
