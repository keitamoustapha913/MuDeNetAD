"""Generate a bottle prediction without accessing any test annotations."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from bottle_parts import BottleParts, read


def infer(training, image_path, output, validation=None):
    cv.setNumThreads(1)
    model = BottleParts([read(f) for f in sorted(training.glob("*.png"))])
    image = read(image_path)
    score, (events, *_) = model.predict(image)
    encoded = np.rint(255 * score).astype(np.uint8)
    report = {"events": events, "foreground_pixels": int((encoded >= 160).sum())}
    maps = {"score": encoded}
    if validation:
        # Calibrate display against independent normal images. A pixel with
        # no larger normal score has empirical upper-tail probability 1/(N+1).
        files = sorted(validation.glob("*.png"))
        if not files:
            raise ValueError("Calibration requires normal validation images")
        above = np.zeros_like(score, dtype=np.int32)
        for path in files:
            reference, _ = model.predict(read(path))
            above += reference >= score
        maps["normal_percentile"] = np.rint(
            255 * (len(files) - above) / (len(files) + 1)
        ).astype(np.uint8)
        report["calibration_images"] = len(files)
    output.mkdir(exist_ok=True, parents=True)
    for name, pixels in maps.items():
        heat = cv.applyColorMap(pixels, cv.COLORMAP_TURBO)
        overlay = cv.addWeighted(image, 0.55, heat, 0.45, 0)
        for suffix, data in [("", pixels), ("_overlay", overlay)]:
            if not cv.imwrite(str(output / f"{name}{suffix}.png"), data):
                raise OSError("Unable to save prediction")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("training", type=Path)
    parser.add_argument("image", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--validation", type=Path)
    args = parser.parse_args()
    infer(args.training, args.image, args.output, args.validation)
