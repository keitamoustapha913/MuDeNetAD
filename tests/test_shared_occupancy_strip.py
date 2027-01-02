import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from normal_parts.shared_occupancy_strip import (
    Inspector,
    Occupancy,
    Part,
    Strip,
    draw,
    endpoint,
    excess,
    find_model,
    limits,
    measure,
    paired,
    supported,
    train,
)


class OccupancyTest(unittest.TestCase):
    ends = (100, 151)

    def part(self, end, y, drop=80):
        pixels = np.zeros((31, 184), "B")
        pixels[:, : end + 16] = 140
        strip = Strip(np.array([30, y]), np.array([1.0, 0.0]), 0.85, pixels)
        return Part(strip, end, drop)

    def test_prefix_rejects_small_holes_and_distant_highlights(self):
        prob = np.zeros(168)
        prob[:70] = 1
        prob[55:60] = 0
        prob[115:130] = 1
        self.assertEqual(endpoint(prob), 70)

    def test_direct_coordinates(self):
        rows = [self.part(n, 40).strip for n in (64, 100, 151)]
        self.assertEqual([p.end for p in measure(rows, None)], [64, 100, 151])

    def test_duplicate_identity(self):
        a, b, c = self.part(99, 30), self.part(102, 80), self.part(150, 130)
        copies = excess([c, b, a], self.ends)
        self.assertTrue(supported(copies, [a, b], self.ends))
        self.assertFalse(supported(copies, [a, c], self.ends))
        self.assertFalse(supported(copies, [a, self.part(102, 80)], self.ends))
        self.assertFalse(excess([a, b], self.ends))
        self.assertFalse(excess([a, b, c, self.part(150, 170)], self.ends))

    def test_extra_localization(self):
        parts = [self.part(n, y) for n, y in [(100, 30), (150, 80), (150, 130)]]
        small, extra = draw(parts, self.ends, (50, 0), (160, 220))
        self.assertFalse(small.any())
        self.assertFalse(extra[30].any())
        self.assertTrue(extra[80, 150] and extra[130, 150])
        _, calibrated = draw(parts, self.ends, limits([parts], self.ends), (160, 220))
        self.assertFalse(calibrated.any())

    def test_short_part_and_companion(self):
        early = self.part(65, 40)
        other = self.part(151, 100)
        short, _ = draw([early, other], self.ends, (50, 0), (150, 220))
        self.assertTrue(short[40, 119])
        self.assertFalse(short[40, 150])
        self.assertFalse(short[100].any())
        guarded, _ = draw([early], self.ends, limits([[early]], self.ends), (150, 220))
        self.assertFalse(guarded.any())

    def test_insufficient_evidence(self):
        self.assertIsNone(train([self.part(100, 30).strip], self.ends, 7))
        self.assertIsNone(Occupancy.learn(None, [], [], 7))
        self.assertEqual(measure([], None), [])

    def test_reaches_source_through_both_wrapper_types(self):
        source = object()
        pair = paired.Inspector(SimpleNamespace(shortfall=source), None)
        layer = SimpleNamespace(
            base=SimpleNamespace(previous=SimpleNamespace(base=pair))
        )
        self.assertIs(find_model(layer), source)
        self.assertIsNone(find_model(SimpleNamespace(previous=None)))

    def test_existing_warning_preserved(self):
        mask = np.eye(10, dtype=bool)
        check = Occupancy(None, None, {})
        self.assertTrue(all(v is mask for v in check.options(None, mask).values()))
        base = Mock()
        base.predict.return_value = mask
        self.assertIs(Inspector(base, None).predict(None), mask)
