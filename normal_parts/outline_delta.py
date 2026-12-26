"""Predict pixels missing from an approximate outline using good objects as targets."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch
from torch.nn import functional as F

from .data import load_normals
from .discontinuity import SurfaceNet
from .outline_extension import extend
from .patch_balance_results import read
from .prompt_outline import bank
from .warning_cache import score, verified_masks


def example(tile, rng):
    transform = cv.getRotationMatrix2D(
        (55.5, 55.5), rng.uniform(0, 360), rng.uniform(0.9, 3.8)
    )
    transform[:, 2] += rng.uniform(-20, 20, 2) - 16
    data = cv.warpAffine(tile, transform, (80, 80), borderMode=cv.BORDER_REFLECT)
    rgb = data[:, :, :3].astype("f")
    target = data[:, :, 3].astype("f") / 255
    if rng.random() < 0.5:
        alternate = rgb * rng.uniform(0.15, 1.3) + rng.uniform(-50, 70, 3)
        rgb += target[..., None] * (alternate - rgb)
    hard = np.uint8(target > 0.5)
    inside = cv.distanceTransform(hard, cv.DIST_L2, 3)
    outside = cv.distanceTransform(1 - hard, cv.DIST_L2, 3)
    # Include accurate and oversized outlines so the model learns when to stop.
    field = cv.resize(
        rng.standard_normal((5, 5)).astype("f"), (80, 80), interpolation=cv.INTER_CUBIC
    )
    prompt = inside - outside > rng.uniform(-5, 7) + field * rng.uniform(0, 6)
    return np.dstack((np.uint8(rgb.clip(0, 255)), np.uint8(prompt) * 255)), target * (
        ~prompt
    )


def train(tiles, seed, steps=1100):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    model = SurfaceNet(4).to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=0.003)
    for i in range(steps):
        if i == steps * 4 // 5:
            opt.param_groups[0]["lr"] = 0.0005
        batch = [example(tiles[k], rng) for k in rng.integers(len(tiles), size=16)]
        inputs, targets = map(np.stack, zip(*batch, strict=True))
        logits = model(torch.from_numpy(inputs))
        loss = F.binary_cross_entropy_with_logits(
            logits,
            F.avg_pool2d(torch.from_numpy(targets), 2),
            pos_weight=torch.tensor(3.0),
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model.eval()


@torch.no_grad()
def proposals(net, image, mask):
    x, y, w, h = cv.boundingRect(mask.astype("uint8"))
    if not w or w * h > mask.size * 0.15:
        return
    box = np.s_[max(0, y - 32) : y + h + 32, max(0, x - 32) : x + w + 32]
    tile = np.dstack((image[box], np.uint8(mask[box]) * 255))
    height, width = tile.shape[:2]
    tile = cv.copyMakeBorder(tile, 0, height % 2, 0, width % 2, cv.BORDER_REFLECT)
    logits = np.mean(
        [np.rot90(net.raw(np.rot90(tile, i).copy()), -i) for i in range(4)], 0
    )
    p = cv.resize(1 / (1 + np.exp(-logits.clip(-50, 50))), tile.shape[1::-1])[
        :height, :width
    ]
    for threshold in (0.5, 0.7, 0.9):
        result = mask.copy()
        local = mask[box]
        result[box] = extend(local, local | (p > threshold), local | (p > threshold))
        yield str(threshold), result


def run(root, cache, seed):
    tiles = bank(load_normals(root / "train/good"))
    net = train(tiles, int(seed))
    base = read(Path("normal_parts_spatial_tip_live.json.xz"))[seed]
    rows = {}
    for key, image, mask, truth in verified_masks(root, cache, seed, base):
        rows[key] = {name: score(m, truth) for name, m in proposals(net, image, mask)}
    return rows


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    result = run(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3])
    with lzma.open(sys.argv[4], "xt") as stream:
        json.dump(result, stream, allow_nan=False)
