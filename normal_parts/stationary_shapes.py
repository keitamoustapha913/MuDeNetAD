"""Test stationary learning on curved synthetic scenes in both contrast polarities."""

import json

import cv2 as cv
import numpy as np
import torch

from .stationary import Stationary


def example(rng, reverse=False, erase=False):
    """Create curved supports, moving distractors, jitter and optional missing material."""
    ref = np.zeros((144, 192), "uint8")
    cv.ellipse(ref, (84, 70), (60, 44), 22, 0, 360, 1, 7)
    cv.line(ref, (117, 109), (161, 133), 1, 6)
    cv.circle(ref, (159, 30), 12, 1, 6)
    y, x = np.argwhere(ref)[rng.integers(ref.sum())]
    region = np.zeros_like(ref)
    cv.circle(region, (int(x), int(y)), 24, 1, -1)
    target = region * ref if erase else np.zeros_like(ref)
    angle = rng.uniform(-1.2, 1.2)
    mat = cv.getRotationMatrix2D((96, 72), angle, 1)
    mat[:, 2] += rng.integers(-2, 3, 2)
    frame = 32 + ref.astype("f") * 135 - target.astype("f") * 135
    for _ in range(3):
        v = tuple(map(int, rng.integers([15, 10], [175, 135])))
        theta = rng.uniform(0, 180)
        cv.ellipse(frame, v, (9, 4), theta, 0, 360, 215, -1)
        cv.ellipse(target, v, (9, 4), theta, 0, 360, 0, -1)
    frame = cv.warpAffine(frame, mat, (192, 144), borderValue=32)
    target = cv.warpAffine(target, mat, (192, 144), flags=cv.INTER_NEAREST) > 0
    gray = np.uint8(np.clip(frame + rng.normal(0, 3, frame.shape), 0, 255))
    if reverse:
        gray = 255 - gray
    return cv.cvtColor(gray, cv.COLOR_GRAY2BGR), target


def run(reverse):
    rng = np.random.default_rng(42)
    train = [example(rng, reverse)[0] for _ in range(96)]
    val = [example(rng, reverse)[0] for _ in range(32)]
    net = Stationary.learn(train, val, 42)
    if net is None:
        raise ValueError("Calibration did not separate the erasures")
    result = {
        "normal_max": net.normal,
        "synthetic_lower_decile": net.edited,
        "limit": net.limit,
    }
    for erase in (False, True):
        rows = []
        for _ in range(60):
            im, mask = example(rng, reverse, erase)
            p = net.predict(im)
            if p is None:
                p = np.zeros_like(mask)
            hits = int((p & mask).sum())
            rows.append(
                (
                    int(p.any()),
                    hits,
                    int(p.sum()),
                    int(mask.sum()),
                    2 * hits / max(1, int(p.sum() + mask.sum())),
                )
            )
        alarms, hits, predicted, foreground, score = map(sum, zip(*rows))
        counts = {
            "images": len(rows),
            "alerts": alarms,
            "hits": hits,
            "predicted": predicted,
            "foreground": foreground,
        }
        if erase:
            counts.update(
                dice=2 * hits / (predicted + foreground), mean_dice=score / len(rows)
            )
        result["erased" if erase else "clean"] = counts
    return result


if __name__ == "__main__":
    torch.set_num_threads(2)
    cv.setNumThreads(1)
    print(
        json.dumps({"light": run(False), "dark": run(True)}, indent=2, allow_nan=False)
    )
