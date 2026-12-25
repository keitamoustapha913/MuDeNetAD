"""Learn to realign coarse masks from simulated errors on normal image crops."""

import cv2 as cv
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def crop(images, rng, side=64):
    im = images[rng.integers(len(images))]
    y, x = rng.integers(np.array(im.shape[:2]) - side + 1)
    return cv.cvtColor(im[y : y + side, x : x + side], cv.COLOR_BGR2GRAY)


def example(images, rng, side=64):
    bg = crop(images, rng, side)
    source = crop(images, rng, side)
    target = np.zeros_like(bg)
    center = rng.integers(side // 4, 3 * side // 4, 2)
    if rng.random() < 0.5:
        axes = rng.integers(5, side // 2, 2)
        cv.ellipse(
            target, tuple(center), tuple(axes), rng.uniform(0, 180), 0, 360, 1, -1
        )
    else:
        points = np.int32(center + rng.normal(0, side / 4, (6, 2)))
        cv.fillConvexPoly(target, cv.convexHull(points), 1)
    if rng.random() < 0.3:
        fg = cv.threshold(source, 0, 1, cv.THRESH_OTSU)[1]
        if 0.06 < fg.mean() < 0.65:
            target = fg
    alpha = cv.GaussianBlur(target.astype("f"), (7, 7), rng.uniform(0.5, 1.8))
    alpha *= rng.uniform(0.45, 1)
    obj = source.astype("f") * rng.uniform(0.55, 1.35) + rng.uniform(-65, 75)
    mixed = np.clip(bg * (1 - alpha) + obj * alpha, 0, 255).astype("f")
    # Perturb the contour independently of the appearance edit.
    yy, xx = np.indices(target.shape, dtype="f")
    delta = cv.resize(
        rng.normal(0, rng.uniform(1, 5), (5, 5, 2)).astype("f"),
        target.shape,
        interpolation=cv.INTER_CUBIC,
    )
    coarse = cv.remap(
        target,
        xx + delta[:, :, 0],
        yy + delta[:, :, 1],
        cv.INTER_NEAREST,
        borderMode=cv.BORDER_REPLICATE,
    )
    size = 2 * int(rng.integers(4)) + 1
    morph = cv.erode if rng.random() < 0.5 else cv.dilate
    coarse = morph(coarse, cv.getStructuringElement(cv.MORPH_ELLIPSE, (size, size)))
    return inputs(mixed, coarse), target


def inputs(gray, mask):
    local = gray - cv.GaussianBlur(gray, (9, 9), 2)
    return np.stack(
        [gray / 128 - 1, local / 24, abs(local) / 24, mask.astype("f") * 2 - 1]
    )


def train(images, seed, steps=800):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    layers = []
    for i, d in enumerate((1, 1, 2, 4, 2, 1)):
        layers.extend(
            (nn.Conv2d(4 if i == 0 else 12, 12, 3, padding=d, dilation=d), nn.SiLU())
        )
    model = nn.Sequential(*layers, nn.Conv2d(12, 1, 1)).to(
        memory_format=torch.channels_last
    )
    opt = torch.optim.AdamW(model.parameters(), lr=0.004)
    for i in range(steps):
        if i == steps * 4 // 5:
            opt.param_groups[0]["lr"] = 0.001
        x, y = map(np.stack, zip(*(example(images, rng) for _ in range(16))))
        logits = model(
            torch.from_numpy(x).contiguous(memory_format=torch.channels_last)
        )[:, 0]
        loss = F.binary_cross_entropy_with_logits(
            logits, torch.tensor(y, dtype=torch.float32)
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model.eval()


@torch.no_grad()
def proposals(model, image, mask):
    keys = ("loose", "balanced", "tight")
    if not mask.any():
        return dict.fromkeys(keys, mask)
    x, y, w, h = cv.boundingRect(np.uint8(mask))
    area = np.s_[max(0, y - 16) : y + h + 16, max(0, x - 16) : x + w + 16]
    gray = cv.cvtColor(image[area], cv.COLOR_BGR2GRAY).astype("f")
    z = inputs(gray, mask[area])
    logits = model(torch.from_numpy(z[None]))[0, 0].numpy()
    result = {}
    for key, cut in zip(keys, (-0.7, 0, 0.7), strict=True):
        out = np.zeros_like(mask)
        out[area] = logits > cut
        result[key] = out
    return result


def contrast_core(image, mask):
    """Trim a large unsupported margin only with strong foreground contrast."""
    if not mask.any():
        return None
    near = (cv.dilate(np.uint8(mask), np.ones((19, 19), "uint8")) > 0) & ~mask
    if not near.any():
        return None
    field = cv.blur(cv.cvtColor(image, cv.COLOR_BGR2GRAY).astype("f"), (5, 5))
    center = np.median(field[mask])
    background = np.median(field[near])
    scale = max(2, np.median(abs(field[near] - background)))
    if abs(center - background) <= 3 * scale:
        return None
    level = background + 0.2 * (center - background)
    core = mask & ((field > level) if center > background else (field < level))
    if not 0.5 < core.sum() / mask.sum() < 0.75:
        return None
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (5, 5))
    return mask & (cv.dilate(np.uint8(core), kernel) > 0)


def alternatives(model, image, mask):
    outputs = proposals(model, image, mask)
    grow = outputs["loose"] | mask
    core = contrast_core(image, mask)
    return {
        **outputs,
        "grow": grow,
        "trim": core if core is not None else mask,
        "combined": core if core is not None else grow,
    }
