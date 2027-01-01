import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from normal_parts import shared_experts as ex


class ExpertTests(unittest.TestCase):
    def setUp(self):
        self.image = np.zeros((80, 80, 3), "B")
        self.crops = [(0, 0, 40, None), (40, 0, 40, None), (0, 40, 40, None)]
        self.role = (0, 0)
        self.prior = np.zeros((80, 80), bool)

    def test_group_by_predicted_identity(self):
        part = SimpleNamespace(radius=5, region=np.ones((40, 40), bool), model=None)
        probs = np.array([[0.9, 0.1], [0.1, 0.9], [0.7, 0.3]])
        with (
            patch.object(ex.scars, "cuts", return_value=self.crops),
            patch.object(ex.portions, "descriptors", return_value=None),
            patch.object(ex.portions.roles, "probs", return_value=probs),
        ):
            result = dict(ex.groups(self.image, [part]))
        self.assertEqual(result[self.role], self.crops[::2])
        self.assertEqual(result[0, 1], [self.crops[1]])

    def test_averaging_reduces_isolated_response(self):
        m = np.zeros((40, 40), "f")
        m[20, 20] = 1
        with patch.object(ex.previous, "scores", side_effect=[[m], [m * 0]]):
            row = next(ex.responses(None, None, np.ones_like(m), self.crops[:1]))
        self.assertEqual(row["point"].max(), 0.5)
        self.assertAlmostEqual(row["complete"].max(), 0.02)
        self.assertEqual(row["expert"].max(), 0)

    def test_buffer_excludes_marginal_alarm(self):
        keys = ["shared", "expert", "point", "complete"]
        model = ex.Experts(None, {}, {self.role: dict.fromkeys(keys, 0.8)}, 1)
        m = np.zeros((40, 40), "f")
        m[5:10, 5:10] = 0.82
        with patch.object(
            model,
            "fields",
            return_value=[(self.role, self.crops[1], dict.fromkeys(keys, m))],
        ):
            result = model.options(self.image, self.prior)
        self.assertFalse(result["complete"].any())
        self.assertTrue(result["unbuffered"][5, 45])
        self.assertFalse(self.prior.any())

    def test_existing_warning_prevents_review(self):
        model = ex.Experts(None, {}, {}, 0)
        self.prior[5, 5] = True
        self.assertTrue(
            all(v is self.prior for v in model.options(self.image, self.prior).values())
        )

    def test_no_inventory_disables_training(self):
        self.assertIsNone(ex.Experts.learn(None, [], [], 42))
        depth = SimpleNamespace(model=SimpleNamespace(parts=[]))
        self.assertIsNone(ex.Experts.learn(depth, [self.image], [self.image], 42))
