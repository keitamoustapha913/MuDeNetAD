import io
import json
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from boundary_transfer import check, split


class TransferTest(unittest.TestCase):
    def test_training_partition(self):
        roots = list(map(Path, "abcde"))
        calls = []

        def generate(paths, seed):
            ids = np.array([ord(p.name) for p in paths])
            return ids[:, None], ids

        def fit(rows, seed):
            x, y = rows
            np.testing.assert_array_equal(x[:, 0], y)
            calls.append("".join(map(chr, y)))
            return calls[-1]

        def archive(path, *args):
            return io.BytesIO(json.dumps([path.name, 42, []]).encode())

        def inspect(path, paths, predict):
            models = predict(None, None, None)
            self.assertEqual(models["three"], "abc")
            self.assertNotIn(path.name, models["four"])
            self.assertEqual(len(models["four"]), 4)
            self.assertEqual(models["five"], "abced")
            return [path.name, 42, {}]

        with (
            patch("boundary_transfer.lzma.open", side_effect=archive),
            patch("boundary_transfer.examples", side_effect=generate),
            patch("boundary_transfer.train", side_effect=fit),
            patch("boundary_transfer.inspect_archive", side_effect=inspect),
            patch("boundary_transfer.review", side_effect=lambda nets, *_: nets),
            patch("boundary_transfer.summarize", return_value=[]),
            patch.object(Path, "read_text", return_value=""),
        ):
            results = list(check(roots, [Path("e"), Path("d")], 42))
        self.assertEqual(calls, ["abc", "abced", "abcd", "abce"])
        self.assertEqual(len(results), 2)

    def test_duplicates_and_unknown_target(self):
        roots = list(map(Path, "abcde"))
        self.assertEqual(split(roots, ["e", "d"]), roots[:3])
        for pair in (["e", "e"], ["a", "z"], ["a"]):
            with self.assertRaises(ValueError):
                split(roots, pair)
        with self.assertRaises(ValueError):
            split(roots[:-1] + [roots[0]], ["b", "c"])
