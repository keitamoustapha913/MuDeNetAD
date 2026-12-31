import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from final_collection import finish, live_layout, live_resume


class FinalCollectionTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.directory = Path(tmp.name)
        self.roots = [self.directory / k for k in ("a", "b")]
        self.rows = {
            "good/0": [0, 0, 0],
            "logical_anomalies/0": [2, 2, 2],
            "structural_anomalies/0": [1, 1, 1],
        }
        self.manifest = {"products": [{"keys": list(self.rows)}] * 2}
        signature = json.dumps(self.manifest).encode()
        (self.directory / "manifest.json").write_bytes(signature)
        live_resume.save_rows(
            self.directory / "product-0.counts",
            signature,
            self.rows,
            np.ones((1, 2, 3)),
        )
        self.last = np.array([[[1.0, 2.0, -np.inf]]])

    def evaluate(self, after):
        with (
            patch.object(live_resume, "manifest", side_effect=[self.manifest, after]),
            patch.object(
                live_layout, "prepare", return_value=(None, {"train": self.last})
            ),
            patch.object(live_resume, "fit_one") as fit,
            patch.object(live_resume, "measure", return_value=self.rows),
        ):
            result = finish(self.directory, self.roots, 42)
            self.assertIs(fit.call_args.args[1][-1][1]["train"], self.last)
            return result

    def test_unavailable_candidate_preserved_during_fit(self):
        result = self.evaluate(self.manifest)
        self.assertEqual(result["unavailable"], 1)
        self.assertEqual(result["passed"], 6)
        self.assertEqual(result["final_counts"], self.rows)
        json.dumps(result, allow_nan=False)

    def test_invalid_coordinates_rejected(self):
        self.last[0, 0, 0] = -np.inf
        with self.assertRaisesRegex(ValueError, "Invalid landmarks"):
            self.evaluate(self.manifest)

    def test_input_changes_rejected(self):
        with self.assertRaisesRegex(ValueError, "Inputs changed"):
            self.evaluate({})
