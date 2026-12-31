import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import cv2 as cv
import numpy as np

from normal_parts import live_review as live
from normal_parts import live_review_check as audit


class ReviewTests(unittest.TestCase):
    def setUp(self):
        self.image = np.zeros((320, 640, 3), np.uint8)
        self.mask = np.zeros(self.image.shape[:2], bool)
        self.mask[3, 5] = True
        self.first = Mock()
        self.first.predict.return_value = self.mask
        self.second = Mock()
        self.model = live.Review(
            self.mask.shape,
            (("path", self.first), ("pair", self.second)),
            None,
            np.empty((0, 3)),
        )

    def test_first_warning_goes_to_edge_check(self):
        with patch.object(live.edge_agreement, "predict") as edge:
            self.model.predict(self.image)
            self.assertIs(edge.call_args.args[2], self.mask)
            self.second.predict.assert_not_called()

    def test_prior_skips_fallback(self):
        self.assertIs(self.model.predict(self.image, self.mask), self.mask)
        self.first.predict.assert_not_called()

    def test_bad_inputs(self):
        with self.assertRaises(ValueError):
            self.model.predict(self.image[1:])
        with self.assertRaises(ValueError):
            self.model.predict(self.image, self.mask.astype(np.uint8))
        with self.assertRaises(ValueError):
            live.Review.fit(self.image[None], self.image[None, :0])

    def test_cli_writes_lossless_mask_once(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            photo, prior, output = (
                root / f"{n}.png" for n in ("photo", "prior", "out")
            )
            cv.imwrite(str(photo), self.image)
            cv.imwrite(str(prior), self.mask.astype(np.uint8) * 255)
            with (
                patch.object(live.Review, "learn", return_value={42: self.model}),
                patch(
                    "sys.argv",
                    [
                        "review",
                        str(root),
                        str(photo),
                        str(output),
                        "--prior",
                        str(prior),
                    ],
                ),
            ):
                live.main()
                np.testing.assert_array_equal(
                    cv.imread(str(output), 0), self.mask * 255
                )
                with self.assertRaises(FileExistsError):
                    live.main()

    def test_audit_rejects_missing_or_extra_warning(self):
        k = "logical_anomalies/001"
        with patch.object(audit, "expected", return_value={k: (4, [[0, 0], [3, 5]])}):
            for actual in ({}, {k: [4, 3, 5], "good/001": [0, 0, 1]}):
                with self.assertRaisesRegex(ValueError, "mismatches"):
                    audit.compare({"p": {k: 4}}, {"p": {"42": actual}}, 42)
