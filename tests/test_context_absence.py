import json
import unittest
from pathlib import Path

import numpy as np

from normal_parts.context_absence import ContextAbsence, envelope, recount


class TestContextAbsence(unittest.TestCase):
    def test_envelope(self):
        freq = np.array([[80, 9], [9, 2]])
        np.testing.assert_array_equal(envelope(freq, 0.85), freq >= 9)
        self.assertFalse(envelope(np.zeros((3, 4))).any())
        with self.assertRaises(ValueError):
            envelope(freq, 0)

    def test_predict(self):
        colors = np.zeros(32768, bool)
        colors[-1] = True
        region = np.array([[True, True], [True, False]])
        model = ContextAbsence(colors, region, 2)
        image = np.full((2, 2, 3), 255, np.uint8)
        image[0, 0] = 0
        self.assertFalse(model.predict(image).any())
        image[0, 1] = 0
        np.testing.assert_array_equal(
            model.predict(image), [[True, True], [False, False]]
        )

        self.assertFalse(model.predict(image, visibility=([0.9, 0.2], 0.5)).any())
        np.testing.assert_array_equal(
            model.predict(image, visibility=([0.9, 0.5], 0.5)), model.predict(image)
        )

    def test_recount(self):
        root = Path(__file__).resolve().parents[1]

        def load(name):
            return json.loads((root / f"normal_parts_{name}_results.json").read_text())

        base, pixels = load("paired_code"), load("code_pixels")
        for mode in ("context_absence", "context_outside"):
            data = load(mode)
            for product, runs in base.items():
                for seed, record in runs.items():
                    prior, new = recount(
                        record, pixels[product][seed], data[product][seed]
                    )
                    if not record["links"]:
                        self.assertEqual(prior, new)
                    else:
                        self.assertGreaterEqual(new["overlap"], prior["overlap"])
                        if mode == "context_absence":
                            self.assertGreater(new["dice"], prior["dice"])
                            self.assertGreater(new["mean"], prior["mean"])
                            _, guarded = recount(
                                record,
                                pixels[product][seed],
                                data[product][seed],
                                require_parts=True,
                            )
                            self.assertGreater(guarded["dice"], prior["dice"])
                            self.assertGreater(guarded["mean"], prior["mean"])
