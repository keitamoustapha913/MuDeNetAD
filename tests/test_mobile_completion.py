import json
import unittest
from pathlib import Path
from unittest.mock import Mock

import numpy as np

from normal_parts.mobile_completion import MobileCompletion
from normal_parts.mobile_completion_results import verify


class MobileCompletionTests(unittest.TestCase):
    def test_priority_and_abstention(self):
        prior, shape, attachment = Mock(), Mock(), Mock()
        model = MobileCompletion(prior, shape, attachment)
        blank = np.zeros((8, 8), bool)
        prior.predict.return_value = np.eye(8, dtype=bool)
        shape.masks.return_value = {"depth": blank}
        self.assertIs(model.predict(None), prior.predict.return_value)
        found = ~prior.predict.return_value
        shape.masks.return_value = {"depth": found}
        self.assertIs(model.predict(None), found)
        attachment.predict.assert_not_called()
        shape.masks.return_value = {"depth": blank}
        prior.predict.return_value = blank
        attachment.predict.return_value = None
        self.assertIs(model.predict(None), blank)
        attachment.predict.return_value = found
        self.assertIs(model.predict(None), found)

    def test_pass_through(self):
        prior = Mock()
        model = MobileCompletion(prior, None, None)
        self.assertIs(model.predict(None), prior.predict.return_value)

    def test_replay(self):
        root = Path(__file__).resolve().parents[1]
        runs = json.loads(
            (root / "normal_parts_mobile_completion_results.json").read_text()
        )
        for report in verify(runs, root)["screw_bag"].values():
            old, new = report["prior"], report["full"]
            self.assertEqual(old["clean"], new["clean"])
            self.assertEqual(old["logical_anomalies"], new["logical_anomalies"])
            for metric in ("dice", "mean"):
                self.assertGreater(
                    new["structural_anomalies"][metric],
                    old["structural_anomalies"][metric],
                )
        masks = next(iter(runs["screw_bag"]["42"]["images"].values()))
        masks["full"][2] += 1
        with self.assertRaisesRegex(ValueError, "prediction counts"):
            verify(runs, root)
