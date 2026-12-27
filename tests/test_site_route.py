import unittest

from normal_parts.extent_mass_results import read
from normal_parts.five_product_audit import audit
from normal_parts.site_route import candidate
from normal_parts.site_route_results import select, spatial, with_frame


class RouteTest(unittest.TestCase):
    def test_decisions(self):
        self.assertEqual(candidate(1, 0.95, 1), "spatial")
        self.assertEqual(candidate(1.1, 0.94, 1), "spatial")
        self.assertEqual(candidate(1.1, 0.95, 0.95), "stationary")
        self.assertEqual(candidate(1.1, 0.95, 0.94), "mobile")

    def test_reference_fallback(self):
        base = {"x": {"sample": [5, 1, 1]}}
        evidence = {"x": [{"separation": 2, "validation": 1, "stable": 1}, {}]}
        fixed = {"x": [{"mass42": [9, 10]}, {}]}
        self.assertEqual(select(base, evidence, fixed, {"x": {}}, "42"), base)
        fixed["x"][0]["mass42"] = [10, 10]
        with self.assertRaises(ValueError):
            select(base, evidence, fixed, {"x": {}}, "42")

    def test_five_products(self):
        data = [read(m) for m in ["site_set", "site_chroma", "mobile_set"]]
        for seed in ("42", "7"):
            old = spatial(seed)
            new = select(old, *data, seed)
            enhanced = with_frame(new, seed)
            self.assertEqual(enhanced, with_frame(new, seed, contrast=True))
            for name, group, stats in audit(enhanced):
                if group == "logical_anomalies" and name == "pushpins":
                    self.assertEqual(stats[2], 0)
                    self.assertGreater(stats[1], 80)
            changed = {name for name in old if old[name] != new[name]}
            self.assertEqual(changed, {"pushpins", "screw_bag"})
            for name, group, values in audit(new):
                if group == "logical_anomalies" and name in changed:
                    self.assertTrue(values[-1])

    def test_separate_inventory_alarms(self):
        data = read("mobile_set")
        for s in ("42", "7"):
            rows = data["screw_bag"][s]
            self.assertEqual(len(rows), 341)
            self.assertTrue(any(a != b for a, b in rows.values()))
            self.assertTrue(all(a[0] == b[0] for a, b in rows.values()))
