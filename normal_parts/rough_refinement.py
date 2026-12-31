"""Refine coarse warnings using simulated defects in healthy photographs."""

import cv2 as cv
import numpy as np
import torch
from torch import nn

from . import surface_choice, surface_indent
from .data import read


def patches(root, split="train", amount=16):
    paths = sorted(root.glob(f"{split}/good/*.png"))
    rng = np.random.default_rng(42)
    out = []
    for p in paths[:: max(1, len(paths) // 32)][:32]:
        im = read(p)
        for _ in range(amount):
            y, x = rng.integers(np.array(im.shape[:2]) - 95)
            out.append(im[y : y + 96, x : x + 96].copy())
    return out


def describe(patch, mask):
    x = cv.resize(patch, (48, 48), interpolation=cv.INTER_AREA).astype("f")
    coarse = cv.resize(mask.astype("f"), (48, 48), interpolation=cv.INTER_AREA)
    return np.dstack([x / 128 - 1, (x - cv.blur(x, (9, 9))) / 32, coarse])


def edit_patch(patch, rng):
    edit = surface_choice.split if rng.random() < 0.5 else surface_indent.damage
    changed, target = edit(patch, patch, rng)
    target = (target > 0.5).astype("f")
    blurred = cv.GaussianBlur(target, (0, 0), rng.uniform(5, 15))
    offset = rng.normal(0, 4, 2)
    blurred = cv.warpAffine(
        blurred, np.float32([[1, 0, offset[0]], [0, 1, offset[1]]]), target.shape
    )
    rough = blurred > blurred.max() * rng.uniform(0.2, 0.7)
    return changed, rough, target > 0


def example(patch, rng):
    changed, rough, target = edit_patch(patch, rng)
    return describe(changed, rough), cv.resize(
        target.astype("f"), (48, 48), interpolation=cv.INTER_AREA
    )


@torch.random.fork_rng(devices=[])
def fit(samples, seed, steps=600):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    net = nn.Sequential(
        nn.Conv2d(7, 12, 3, padding=1),
        nn.SiLU(),
        nn.Conv2d(12, 12, 3, padding=2, dilation=2),
        nn.SiLU(),
        nn.Conv2d(12, 12, 3, padding=4, dilation=4),
        nn.SiLU(),
        nn.Conv2d(12, 1, 1),
    ).to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    x, y = map(np.stack, zip(*(example(p, rng) for p in samples), strict=True))
    x = torch.from_numpy(x).permute(0, 3, 1, 2)
    y = torch.from_numpy(y)
    for _ in range(steps):
        ids = torch.randint(len(x), (16,))
        logits = net(x[ids]).squeeze(1)
        prob = logits.sigmoid()
        dice = (2 * (prob * y[ids]).sum((1, 2)) + 1) / ((prob + y[ids]).sum((1, 2)) + 1)
        loss = (
            nn.functional.binary_cross_entropy_with_logits(logits, y[ids]) - dice.mean()
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


def preserve(score, mask):
    """Move exactly the incoming number of pixels, breaking ties in grid order."""
    n = int(mask.sum())
    if not n or np.count_nonzero(score > 0) < n:
        return mask
    selected = np.zeros_like(mask, bool)
    selected.flat[np.argsort(-score.ravel(), kind="stable")[:n]] = True
    return selected


@torch.no_grad()
def refine(nets, image, mask):
    if not mask.any() or min(mask.shape) < 96:
        return mask
    y, x = np.where(mask)
    cy, cx = np.rint([y.mean(), x.mean()]).astype(int)
    i, j = np.clip([cy - 48, cx - 48], 0, np.array(mask.shape) - 96)
    if not (i <= y.min() and y.max() < i + 96 and j <= x.min() and x.max() < j + 96):
        return mask
    crop = np.s_[i : i + 96, j : j + 96]
    a = describe(image[crop], mask[crop])
    x = torch.from_numpy(a).permute(2, 0, 1)[None]
    score = np.mean(
        [cv.resize(net(x).sigmoid()[0, 0].numpy(), (96, 96)) for net in nets], axis=0
    )
    out = np.zeros_like(mask, bool)
    out[crop] = preserve(score, mask[crop])
    return out


def models(samples):
    return [fit(samples, s) for s in (42, 7)]


def inspector(root, seed, nets):
    from . import region_depth

    detect = region_depth.inspector(root, seed)

    def predict_mask(image, previous):
        if previous.any():
            return previous
        return refine(nets, image, detect(image, previous))

    return predict_mask
