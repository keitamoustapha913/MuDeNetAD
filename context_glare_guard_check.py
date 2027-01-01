"""Compare the validation-only warnings with an independent brightness gate."""

import json
import sys
from pathlib import Path

import cv2 as cv
import torch

from context_cells_check import annotations
from context_density import project
from context_glare import BrightReview, fit, scales
from context_glare_guard import excess, limits, restrict, usable
from normal_parts.data import read
from normal_parts.warning_cache import score


def check(root, all_scales=False, skip=False):
    train = [scales(read(p, 320)) for p in sorted((root / "train/good").glob("*.png"))]
    bank = torch.cat([x.reshape(-1, 4)[::31] for x in train])
    valid = [
        scales(read(p, 320)) for p in sorted((root / "validation/good").glob("*.png"))
    ]
    thresholds = limits(train + valid)
    if all_scales:
        thresholds = list(
            zip(*(limits(train + valid, i) for i in range(4)), strict=True)
        )
    if skip:
        thresholds = usable(thresholds)
    models = {
        str(seed): BrightReview(fit(bank, seed) if seed else None, valid)
        for seed in (0, 42, 7)
    }
    runs = {k: [{}, {}] for k in models}
    for path in sorted((root / "test").glob("*/*.png")):
        x = scales(read(path, 320))
        local = x[:, :, 2].numpy()
        if (
            excess(x, thresholds[0]).max() <= 0
            if all_scales
            else local.max() <= thresholds[0]
        ):
            continue
        masks = {k: m.options(x)[-1] for k, m in models.items()}
        truth = annotations(root, [path])[0]
        key = path.parent.name + "/" + path.stem
        for k, mask in masks.items():
            for rows, level in zip(runs[k], thresholds, strict=True):
                proposal = (
                    restrict(mask, excess(x, level), 0)
                    if all_scales
                    else restrict(mask, local, level)
                )
                if proposal.any():
                    rows[key] = score(project(proposal, truth.shape), truth)
    return [root.name, thresholds, runs]


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(
        json.dumps(
            check(
                Path(sys.argv[1]),
                "--all" in sys.argv or "--usable" in sys.argv,
                "--usable" in sys.argv,
            ),
            allow_nan=False,
        )
    )
