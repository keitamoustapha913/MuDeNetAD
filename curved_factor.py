"""Cross synthetic edit seeds with optimizer runs while sharing component discovery."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from curved_consensus import eligible
from localization_metrics import load_mask
from normal_parts.data import load_normals, read
from normal_parts.site_curved import fields, fit, outline, peak, simulate
from normal_parts.site_exposure import discover, downsample
from normal_parts.site_exposure import fit as fit_modes
from normal_parts.site_interior import crops
from normal_parts.warning_cache import score


def fixed_edits(seed):
    rng = np.random.default_rng(seed)

    def edit(image, _):
        return simulate(image, rng)

    return edit


def inspect(root, edit_seed, *, copies=1, train_seeds=(31, 37)):
    train, valid = (load_normals(root / s / "good") for s in ("train", "validation"))
    support = discover(fit_modes(downsample(train), 31), train)
    if support is None:
        raise ValueError("No component crops")
    a, b = (
        [c for im in images for _, c in crops(im, support)] for images in (train, valid)
    )
    keys = eligible(root.name)
    photos = [read(root / "test" / (k + ".png")) for k in keys]
    patches = [list(crops(im, support)) for im in photos]
    for net_seed in train_seeds:
        net = fit(a * copies, net_seed, edit=fixed_edits(edit_seed))
        limits = [
            float(max(peak(m) for _, m, _ in fields(net, bank))) for bank in (a, b)
        ]
        limit = max(limits)
        rows = {}
        healthy = 0.0
        for key, image, parts in zip(keys, photos, patches, strict=True):
            mask = np.zeros(image.shape[:2], bool)
            response = 0.0
            for ((x, y), _), (_, m, _) in zip(
                parts, fields(net, [c for _, c in parts]), strict=True
            ):
                value = float(peak(m))
                response = max(response, value)
                if value > limit:
                    r = support.scale
                    mask[y - r : y + r, x - r : x + r] |= (
                        cv.resize(outline(m).astype("f"), (2 * r, 2 * r)) > 0.5
                    )
            if key.startswith("good/"):
                healthy = max(healthy, response)
                if not mask.any():
                    continue
                truth = np.zeros_like(mask)
            else:
                path = root / "test" / (key + ".png")
                truth = load_mask(root, path.parent.name, path, mask.shape)
            rows[key] = [response, score(mask, truth)]
        yield [root.name, edit_seed, net_seed, len(keys), limits, healthy, rows]


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for result in inspect(Path(sys.argv[1]), int(sys.argv[2])):
        print(json.dumps(result, allow_nan=False), flush=True)
