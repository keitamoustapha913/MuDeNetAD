import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from learned_composition import Inspector, run


class IntegratedTest(unittest.TestCase):
    def test_only_refine_active_alerts_with_supported_proposal(self):
        image = np.zeros((12, 10, 3), "B")
        prior = np.zeros(image.shape[:2], bool)
        scene = Mock()
        scene.predict.return_value = prior
        partner = Mock()
        inspector = Inspector(scene, partner)
        self.assertIs(inspector.predict(image), prior)
        partner.options.assert_not_called()
        prior[3, 3] = True
        partner.options.return_value = {}
        self.assertIs(inspector.predict(image), prior)
        moved = np.roll(prior, 1, axis=0)
        partner.options.return_value = {"depth": moved, "center": prior}
        self.assertIs(inspector.predict(image), moved)
        self.assertIs(Inspector(scene, None).predict(image), prior)

    def test_resume_without_serializing_landmarks(self):
        counts = {
            "good/0": [0, 0, 0],
            "logical_anomalies/0": [5, 5, 5],
            "structural_anomalies/0": [5, 5, 5],
        }
        products = [{"keys": list(counts)}] * 2
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch(
                "learned_composition.signature", return_value=(b"abc", products)
            ) as signature,
            patch(
                "learned_composition.live_layout.prepare",
                return_value=(None, {"train": np.array([-np.inf])}),
            ) as prepare,
            patch("learned_composition.live_resume.fit_one"),
            patch("learned_composition.Inspector.fit"),
            patch("learned_composition.measure", return_value=counts) as measure,
        ):
            directory = Path(tmp)
            roots = [directory / "a", directory / "b"]
            first = run(roots, 42, directory)
            self.assertEqual(first["passed"], 6)
            self.assertEqual(run(roots, 42, directory), first)
            self.assertEqual(measure.call_count, 2)
            self.assertEqual(prepare.call_count, 2)
            path = directory / "counts-1.json"
            path.write_bytes(path.read_bytes() + b" ")
            with self.assertRaisesRegex(ValueError, "Damaged counts"):
                run(roots, 42, directory)
            signature.return_value = (b"changed", products)
            with self.assertRaisesRegex(ValueError, "inputs changed"):
                run(roots, 42, directory)
