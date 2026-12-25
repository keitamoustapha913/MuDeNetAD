import unittest

from normal_parts.paired_errors import compare


class PairedErrorsTests(unittest.TestCase):
    def test_empty_disjoint_and_exactly_half(self):
        rows = {
            "d/1": [4, 0, 0],
            "d/2": [4, 0, 4],
            "d/3": [4, 2, 4],
            "good/1": [0, 0, 5],
        }
        other = rows | {"d/1": [4, 0, 1]}
        result = compare({"42": rows, "7": other}, "d")
        self.assertEqual(result["images"], 3)
        self.assertEqual(result["both_empty"], 0)
        self.assertEqual(result["both_missed"], 2)
        self.assertEqual(result["both_below_half"], 2)
        loss = result["mean_dice_loss_points"]["42"]
        self.assertAlmostEqual(loss["missing"], 175 / 3)
        self.assertAlmostEqual(loss["extra"], 25)

    def test_mismatched_ground_truth(self):
        with self.assertRaises(ValueError):
            compare({"42": {"d/1": [2, 1, 1]}, "7": {"d/1": [3, 1, 1]}}, "d")
