"""Look for smaller copies of patterns discovered on normal inventory images."""

import cv2 as cv
import numpy as np
import torch
from torch import nn

from . import shared_occurrences as occ
from .data import read

SCALES = (0.5, 0.625, 0.75)


def patterns(training):
    _, bank, count = occ.discover(occ.gray(training))
    template = bank[0, 0].numpy()
    width = read(training[0]).shape[1]
    return resize(template, round(len(template) * width / 128)), count


def resize(template, side):
    return cv.resize(template, (side, side), interpolation=cv.INTER_CUBIC)


def best(gray, pattern):
    response = cv.matchTemplate(gray.astype("f"), pattern, cv.TM_CCOEFF_NORMED)
    _, score, _, (x, y) = cv.minMaxLoc(response)
    return score, (x, y, len(pattern))


def small(gray, template):
    return max(best(gray, resize(template, round(s * len(template)))) for s in SCALES)


def crop(box):
    x, y, side = box
    return np.s_[y : y + side, x : x + side]


def relative(patch, pattern):
    high = np.median(patch[pattern > 0])
    low = np.median(patch[pattern <= 0])
    return ((patch.astype("f") - low) / max(float(high) - float(low), 1)).clip(-1, 2)


def pseudo(patch, pattern):
    # Assign bright connected regions whose centers of mass may include a hole.
    labels = cv.connectedComponents((relative(patch, pattern) > 0.5).astype("B"))[1]
    counts = np.bincount(labels[pattern > 0].ravel(), minlength=labels.max() + 1)
    if len(counts) < 2:
        return np.zeros_like(patch, bool)
    return labels == (1 + counts[1:].argmax())


def synthetic(gray, template, scale, rng):
    _, box = best(gray, template)
    patch = gray[crop(box)]
    target = pseudo(patch, template)
    side = round(scale * len(template))
    x, y = rng.integers(np.array(gray.shape[::-1]) - side + 1)
    region = crop((x, y, side))
    alpha = cv.resize(target.astype("f"), (side, side), interpolation=cv.INTER_AREA)
    part = cv.resize(patch, (side, side), interpolation=cv.INTER_AREA)
    out = gray.copy()
    out[region] = np.rint(alpha * part + (1 - alpha) * gray[region]).clip(0, 255)
    mask = np.zeros_like(gray, bool)
    mask[region] = alpha >= 0.5
    return out, mask, (x, y, side)


def features(patch, pattern):
    return np.stack(
        [relative(patch, pattern), pattern / (pattern.std() + 1e-6)]
    ).astype("f")


@torch.random.fork_rng(devices=[])
def train(images, template, seed, steps=250):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    xs, ys = [], []
    for im in images:
        for scale in SCALES:
            edited, mask, box = synthetic(im, template, scale, rng)
            area = crop(box)
            pattern = resize(template, box[-1])
            f = features(edited[area], pattern)
            xs.append(np.stack([resize(channel, 32) for channel in f]))
            ys.append(cv.resize(mask[area].astype("f"), (32, 32)))
    x = torch.tensor(np.stack(xs))
    y = torch.tensor(np.stack(ys))[:, None]
    net = nn.Sequential(
        nn.Conv2d(2, 8, 3, padding=1),
        nn.SiLU(),
        nn.Conv2d(8, 8, 3, padding=2, dilation=2),
        nn.SiLU(),
        nn.Conv2d(8, 1, 1),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.006)
    for i in range(steps):
        ids = torch.randint(len(x), (16,))
        pred = net(x[ids].rot90(i % 4, (-1, -2)))
        loss = nn.functional.binary_cross_entropy_with_logits(
            pred, y[ids].rot90(i % 4, (-1, -2))
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.requires_grad_(False)


def outline(gray, template, box, net):
    area = crop(box)
    pattern = resize(template, box[-1])
    patch = gray[area]
    f = features(patch, pattern)
    z = net(torch.tensor(f)[None])[0, 0].numpy()
    for name, pixels in [
        ("template", pattern > 0),
        ("contrast", pseudo(patch, pattern)),
        ("network", z > 0),
    ]:
        mask = np.zeros_like(gray, bool)
        mask[area] = pixels
        yield name, mask
