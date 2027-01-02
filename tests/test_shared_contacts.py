import unittest
from types import SimpleNamespace

import numpy as np

from normal_parts.shared_contacts import Contacts, learn, nearest, observations, region


def make_pair(a, b):
    y, x = np.indices((91, 221))
    p = SimpleNamespace(
        span=180, along=x - 110, across=y - 45, widths=np.array([45, 45]), depth=24
    )
    mask = np.where(
        x < 110, abs(p.across - (a - 1) * 15) < 3, abs(p.across - (b - 1) * 15) < 3
    )
    return mask.astype("B") * 200, p


class ContactTests(unittest.TestCase):
    def test_extract_and_reverse(self):
        x, p = make_pair(0, 1)
        o = observations(x, p, 100, 15)
        np.testing.assert_array_equal(nearest(o), [0, 1])
        mask = region(p, o, 15)
        self.assertTrue(mask[30, 110])
        self.assertFalse(mask[60, 110])
        self.assertFalse(mask[30, 20])
        p.along = -p.along
        p.across = -p.across
        reversed_obs = observations(x, p, 100, 15)
        np.testing.assert_array_equal(nearest(reversed_obs), [1, 2])
        np.testing.assert_array_equal(mask, region(p, reversed_obs, 15))

    def test_ambiguous_evidence(self):
        x, p = make_pair(1, 1)
        self.assertIsNone(observations(x, 1, 100, 15))
        self.assertIsNone(observations(x * 0, p, 100, 15))
        self.assertIsNone(observations(np.full_like(x, 200), p, 100, 15))
        p.widths[0] = 75
        self.assertIsNone(observations(x, p, 100, 15))

    def test_learn_permuted_relationship(self):
        # The target can differ from the input even for healthy examples.
        train = [observations(*make_pair(i, 2 - i), 100, 15) for i in range(3)]
        predict = learn(train, 42)
        for o in train:
            np.testing.assert_array_equal(predict(o), nearest(o))
        wrong = observations(*make_pair(0, 0), 100, 15)
        np.testing.assert_array_equal(predict(wrong), [2, 2])

    def test_reject_unsupported_data(self):
        x, p = make_pair(1, 1)
        for step in (None, 15):
            detector = Contacts([x * 0, x * 0], [p, p], 1, 100, step, 42)
            self.assertEqual(detector.locate(x, p), {})

    def test_reverse_preserves_order_and_is_involution(self):
        from normal_parts.shared_contacts_control import reverse

        obs = observations(*make_pair(0, 0), 100, 15)
        changed = reverse(obs)
        np.testing.assert_array_equal(nearest(changed), [0, 2])
        self.assertTrue((np.diff(changed[0], axis=1) >= 0).all())
        np.testing.assert_allclose(reverse(changed)[0], obs[0], atol=1e-10)
        np.testing.assert_array_equal(nearest(obs), [0, 0])
