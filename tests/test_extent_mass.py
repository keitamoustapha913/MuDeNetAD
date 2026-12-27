import unittest

from normal_parts.extent_mass_results import decisions, read, report
from normal_parts.logical_scan_results import summarize


class MaterialTest(unittest.TestCase):
    def test_strictly_below_both_normal_minima(self):
        for center, mass, expected in [(1, 9, False), (0, 10, False), (0, 9, True)]:
            flags = decisions(center, mass, [2, 1, 3], [11, 10, 12])
            self.assertEqual(flags["both"], expected)

    def test_replay_counts(self):
        data = read("extent_mass")
        expected = {"42": (7, 7, 81.61), "7": (6, 11, 80.82)}
        seen = set()
        for product, s, methods in report():
            seen.add((product, s))
            run = data[product][s]
            self.assertEqual(len(run["validation"]), 60)
            self.assertEqual(len(run["details"]), 341)
            rows = methods["box_both"]
            for key, counts in rows.items():
                self.assertIn(
                    counts, [methods["box_base"][key], run["details"][key][1]]
                )
                if key.startswith("good/"):
                    self.assertEqual(counts, methods["box_base"][key])
            m = summarize(rows)
            logical = m["logical_anomalies"]
            self.assertEqual(
                (logical["misses"], m["clean"], round(logical["dice"], 2)), expected[s]
            )
            self.assertGreater(
                m["combined"]["dice"],
                summarize(methods["box_center"])["combined"]["dice"],
            )
        self.assertEqual(seen, {("screw_bag", "42"), ("screw_bag", "7")})
