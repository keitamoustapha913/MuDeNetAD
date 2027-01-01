import unittest

from context_replication import merge


class ReplicationTest(unittest.TestCase):
    def test_selects_only_disjoint_changes_and_rejects_duplicate_products(self):
        lines = [
            f"{p} {k} {v}"
            for p in ("p", "q")
            for k, v in (
                ("good/0", "0 0 0 0 0"),
                ("logical_anomalies/0", "4 3 4 3 4"),
                ("structural_anomalies/0", "3 0 1 0 1"),
            )
        ]
        fresh = [["p", 7, 3, {"structural_anomalies/0": [3, 2, 2]}]]
        options = {"larger": [3, 1, 2], "disjoint": [3, 0, 1], "union": [3, 0, 1]}
        archived = [["q", 7, {"structural_anomalies/0": options}]]
        _, _, changes = merge(fresh, archived, lines, 7)
        self.assertEqual(changes, {"structural_anomalies": [0, 0, 1]})
        with self.assertRaises(ValueError):
            merge(fresh, archived * 2, lines, 7)
        options["union"] = [3, 1, 3]
        with self.assertRaises(ValueError):
            merge(fresh, archived, lines, 7)
