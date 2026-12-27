"""One shared surface model trained on synthetic changes across collections."""

import cv2 as cv
import numpy as np
import torch

from .data import read
from .discontinuity import SurfaceNet
from .stroke_surface import stroke


def features(im):
    x = im.astype("f")
    return np.dstack(
        [
            im,
            *[
                (128 + 2 * (x - cv.blur(x, (n, n)))).clip(0, 255).astype("uint8")
                for n in (5, 17)
            ],
        ]
    )


def bank(roots, seed):
    rng = np.random.default_rng(seed)
    crops = []
    for root in roots:
        paths = sorted(root.glob("train/good/*.png"))
        for j in rng.choice(len(paths), 64, replace=False):
            im = read(paths[j])
            for y, x in rng.integers(np.array(im.shape[:2]) - 63, size=(24, 2)):
                crops.append(im[y : y + 64, x : x + 64].copy())
    return np.stack(crops)


def learn(images, seed, steps=900, damage=stroke):
    rng = np.random.default_rng(seed)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = SurfaceNet(9).to(memory_format=torch.channels_last)
        opt = torch.optim.AdamW(net.parameters(), lr=0.003)
        for step in range(steps):
            if step == steps * 4 // 5:
                opt.param_groups[0]["lr"] = 0.0006
            xs = []
            ys = []
            for i, k in enumerate(rng.integers(len(images), size=16)):
                crop = images[k]
                target = np.zeros(crop.shape[:2], "f")
                if i % 4:
                    crop, target = damage(crop, rng)
                xs.append(features(crop))
                ys.append(target)
            pred = net(torch.from_numpy(np.stack(xs)))
            truth = torch.nn.functional.avg_pool2d(torch.from_numpy(np.stack(ys)), 2)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(
                pred, truth, pos_weight=torch.tensor(5.0)
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net.eval()


def proposal(net, im):
    field = net.raw(features(im))
    _, labels = cv.connectedComponents(np.uint8(field > 0))
    sums = np.bincount(labels.ravel(), weights=field.ravel())
    sums[0] = 0
    idx = int(sums.argmax())
    region = labels == idx if idx else labels > 0
    score = float(sums[idx])
    mask = (
        cv.resize(np.uint8(region), im.shape[1::-1], interpolation=cv.INTER_NEAREST) > 0
    )
    return [score, score / max(1, int(region.sum())), float(field.max())], mask


def limits(cal):
    values = np.asarray(cal)
    if (
        values.ndim != 2
        or values.shape[1] != 3
        or not len(values)
        or not np.isfinite(values).all()
    ):
        raise ValueError("Invalid normal calibration")
    return values.max(axis=0)


def accept(stats, cutoffs, area, mode="mass"):
    mass, mean, peak = stats
    if area or mass <= 0:
        return False
    if mode == "mass":
        return mass > cutoffs[0]
    if mode == "confidence":
        return mass > cutoffs[0] and mean > np.log(5)
    if mode == "both":
        return mass > cutoffs[0] and peak > cutoffs[2]
    raise ValueError(mode)


def nick(crop, rng):
    """Replace a short, narrow patch while retaining its normal surroundings."""
    n = len(crop)
    x, y = rng.integers(n // 4, 3 * n // 4, size=2).tolist()
    a = np.zeros((n, n), "f")
    length = int(rng.integers(3, 14))
    width = int(rng.integers(1, 4))
    cv.ellipse(a, (x, y), (length, width), rng.uniform(0, 180), 0, 360, 1, -1)
    a = cv.GaussianBlur(a, (7, 7), rng.uniform(0.4, 1.3))
    tint = rng.uniform(0, 255, 3) if rng.random() < 0.5 else rng.uniform(0, 255)
    damaged = crop + (tint - crop.astype("f")) * (a * rng.uniform(0.6, 1.0))[..., None]
    return damaged.astype("uint8"), a
