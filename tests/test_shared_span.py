import unittest
from unittest.mock import Mock

import numpy as np

from normal_parts.shared_span import Span, code


class TestSpan(unittest.TestCase):
    def test_code_ignores_location(self):
        boxes = np.array([[10, 10, 5, 12, 0], [90, 30, 7, 22, 10]])
        values = code(boxes, [1, 2, 3])
        np.testing.assert_array_equal(values, [[12] * 3, [22] * 3, [1, 2, 3]])
        boxes[:, :2] += 50
        np.testing.assert_array_equal(code(boxes, [1, 2, 3]), values)

    def test_spacing_with_tolerance(self):
        model = Span()
        model.turn = 1
        model.detect = Mock(
            return_value=np.array([[10, 10, 4, 10, 0], [50, 10, 4, 10, 0]])
        )
        model.min_gap = 42
        model.thick = 4
        model.observe = Mock(return_value=((12, 48), np.zeros((20, 36)), None))
        model.offsets = Mock(return_value=np.zeros(2))
        model.range = [3, 5]
        model.hidden = Mock()
        im = np.zeros((60, 20, 3), np.uint8)
        mask, name = model.predict(im, "normal")
        self.assertEqual(name, "spacing")
        self.assertEqual(mask.shape, im.shape[:2])
        self.assertTrue(mask.all())
        self.assertEqual(model.predict(im, "hidden")[1], "absent")
        model.hidden.localize.assert_called_once()

    def test_no_layout(self):
        images = np.zeros((32, 64, 96, 3), np.uint8)
        self.assertIsNone(Span.learn(images, images, 42))

    def test_archived_review(self):
        from normal_parts.shared_span_report import merge, read, report, summary

        for seed, hits, alarms in ((42, 440, 6), (7, 443, 11)):
            base, cases = read(seed)
            self.assertEqual(
                [p for p, v in cases.items() if v], ["splicing_connectors"]
            )
            final = merge(base, cases, "hidden")
            self.assertEqual(sum(map(len, final.values())), 1568)
            stats = report(final)
            self.assertEqual(summary(stats["all"])[4:], [hits, alarms])
            self.assertEqual(
                summary(stats["products"]["splicing_connectors"])[4:], [80, 0]
            )
            self.assertEqual(
                merge(base, cases, "position"), merge(base, cases, "shuffle")
            )
