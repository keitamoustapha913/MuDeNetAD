"""Measure divider-only localization on clean and translated tray images."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from divider_presence import Presence
from divider_registration import Registration, translate
from localization_metrics import load_mask
from normal_parts.data import load_normals, read
from normal_parts.live_grid import shrink
from normal_parts.scene_orientation import SceneOrientation
from recurring_axes import discover


def run(root, seed):
    train = load_normals(root / "train/good")
    valid = load_normals(root / "validation/good")
    axes = discover(
        np.stack([shrink(im) for im in train]),
        np.stack([shrink(im) for im in valid]),
        seed,
    )
    if axes is None:
        return None
    detector = Presence.fit(train, valid, axes, seed)
    if detector is None:
        return None
    reg = Registration.fit(train)
    orient = SceneOrientation.fit(train)
    # Frozen evaluation cohort from the earlier divider experiment, used for scoring only.
    archive = Path(__file__).with_name("divider_edges_results.txt")
    keys = set(
        next(
            json.loads(line.split(" ", 2)[2])["images"]
            for line in archive.read_text().splitlines()
            if line.startswith(f"{root.name} {seed} ")
        )
    )
    trials = [(0, 0), (12, -12), (-20, 20)]
    stats = {
        str(d): {
            method: {"good": 0, "other": 0, "gaps": {}}
            for method in ("fixed", "registered")
        }
        for d in trials
    }
    counts = {}
    for path in sorted(root.glob("test/*/*.png")):
        group = path.parent.name
        counts[group] = counts.get(group, 0) + 1
        key = group + "/" + path.stem
        im, turn = orient.align(read(path))
        if key in keys:
            truth = np.rot90(load_mask(root, group, path, im.shape[:2]), turn)
        for d in trials:
            view = translate(im, d)
            if key in keys:
                gt = translate(np.uint8(truth), d) > 0
            for method, mask in [
                ("fixed", detector.predict(view)),
                ("registered", reg.predict(detector, view)),
            ]:
                dest = stats[str(d)][method]
                if key in keys:
                    dest["gaps"][key] = [
                        int(gt.sum()),
                        int((gt & mask).sum()),
                        int(mask.sum()),
                    ]
                elif mask.any():
                    dest["good" if group == "good" else "other"] += 1
    if not keys or any(
        set(row["gaps"]) != keys for t in stats.values() for row in t.values()
    ):
        raise ValueError("Missing gap observations")
    return {
        "counts": counts,
        "low": reg.low.tolist(),
        "high": reg.high.tolist(),
        "trials": stats,
    }


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for seed in [42, 7]:
        print(seed, json.dumps(run(Path(sys.argv[1]), seed)), flush=True)
