import unittest
from unittest.mock import Mock

import numpy as np

from normal_parts.attachment_extent import AttachmentInspector, confirmed
from normal_parts.attachment_extent_results import paired
from normal_parts.warning_cache import score


class AttachmentTest(unittest.TestCase):
    def setUp(self):
        self.target = np.eye(8, dtype=bool)
        self.wrong = np.fliplr(self.target)
        self.a = [True, [80, 80], [35, 80], {"joint": self.target}]
        self.b = [True, [81, 78], [79, 36], {"joint": self.target}]

    def test_requires_shared_shortening(self):
        self.assertTrue(confirmed(self.a, self.b, 1, True))
        self.assertFalse(confirmed(self.a, None, 6, False))
        self.b[2] = [80, 44]
        self.assertFalse(confirmed(self.a, self.b, 6, False))
        self.b[2] = [80, 35]
        self.b[3] = {}
        self.assertFalse(confirmed(self.a, self.b, 6, True))

    def test_replay_matches_mask_on_reversals_and_silent_images(self):
        def record(seed, result):
            row = [*result[:3], {"joint": score(result[3]["joint"], self.target)}]
            return {"count": 1, "images": {"k": row}, "seed": seed, "tolerance": 6}

        for occupied in (True, False):
            old = self.wrong if occupied else np.zeros_like(self.wrong)
            prior = Mock()
            prior.predict.return_value = old
            for reverse in (True, False):
                self.b[0] = reverse
                fits = []
                for result in (self.a, self.b):
                    model = Mock()
                    model.pair.extent.tolerance = 6
                    model.inspect.return_value = result
                    fits.append(model)
                out = AttachmentInspector(prior, tuple(fits)).predict(None)
                expected = self.target if reverse or not occupied else old
                np.testing.assert_array_equal(out, expected)
                before = {"k": score(old, self.target)}
                after = paired(before, record(42, self.a), record(7, self.b))
                self.assertEqual(after["k"], score(out, self.target))
                self.assertEqual(before["k"], score(old, self.target))

    def test_declines_duplicate_starts_and_invalid_counts(self):
        item = {
            "count": 1,
            "images": {"k": [True, [], [80, 35], {"joint": [8, 9, 10]}]},
            "seed": 42,
            "tolerance": 6,
        }
        with self.assertRaises(ValueError):
            paired({"k": [8, 0, 0]}, item, item)
        with self.assertRaises(ValueError):
            paired({"k": [8, 0, 0]}, item, item | {"seed": 7})

    def test_unsupported_products_pass_through(self):
        prior = Mock()
        prior.predict.return_value = self.wrong
        self.assertIs(AttachmentInspector(prior, ()).predict(None), self.wrong)
