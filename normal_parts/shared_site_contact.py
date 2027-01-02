"""Segment unfamiliar silhouettes touching familiar objects."""

import cv2 as cv
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .shared_field_regions import resize
from .shared_mobile_sites import chroma, objects
from .shared_site_shuffle import scramble


def transform(x, shift):
    theta = x.new_zeros(len(x), 2, 3)
    angle = torch.rand(len(x)) * 2 * torch.pi
    theta[:, 0, 0] = theta[:, 1, 1] = angle.cos()
    theta[:, 1, 0] = angle.sin()
    theta[:, 0, 1] = -angle.sin()
    theta[:, :, 2] = torch.bmm(theta[:, :, :2], shift.unsqueeze(2)).squeeze(2)
    grid = F.affine_grid(theta, (len(x), 1, *x.shape[1:]), align_corners=False)
    return F.grid_sample(x[:, None], grid, align_corners=False)[:, 0]


def simulate(x, uniform=True):
    """Overlay two randomly oriented bodies, sometimes altering just the second."""
    n = len(x)
    edited = scramble(x.roll(1, 0))
    if uniform:
        original = x.roll(1, 0)
        occupied = original.amax(1, keepdim=True) > 0.5
        width = original.sum((1, 2), keepdim=True) / occupied.sum(
            2, keepdim=True
        ).clamp_min(1)
        row = torch.arange(x.shape[1])[None, :, None] - (x.shape[1] - 1) / 2
        edited = (width / 2 + 0.5 - row.abs()).clamp(0, 1) * occupied
    altered = torch.arange(n) % 3 != 0
    angle = torch.rand(n) * 2 * torch.pi
    delta = torch.stack([angle.cos(), angle.sin()], 1) * (
        0.12 + 0.25 * torch.rand(n, 1)
    )
    first = transform(x, delta) > 0.5
    second = (
        transform(torch.where(altered[:, None, None], edited, x.roll(1, 0)), -delta)
        > 0.5
    )
    return (first | second).float(), (second & ~first & altered[:, None, None]).float()


@torch.random.fork_rng(devices=[])
def train(bank, seed, uniform=True, normalized=True, steps=240):
    torch.manual_seed(seed)
    net = nn.Sequential(
        nn.Conv2d(1, 8, 3, padding=1),
        nn.SiLU(),
        nn.Conv2d(8, 12, 3, stride=2, padding=1),
        nn.SiLU(),
        nn.Conv2d(12, 16, 3, padding=1),
        nn.SiLU(),
        nn.Conv2d(16, 16, 3, padding=2, dilation=2),
        nn.SiLU(),
        nn.Conv2d(16, 8, 3, padding=1),
        nn.SiLU(),
        nn.Conv2d(8, 1, 1),
    )
    if normalized:
        layers = []
        for layer in net:
            layers.append(layer)
            if isinstance(layer, nn.Conv2d) and layer.out_channels > 1:
                layers.append(nn.BatchNorm2d(layer.out_channels))
        net = nn.Sequential(*layers)
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    for _ in range(steps):
        x, y = simulate(bank[torch.randint(len(bank), (16,))], uniform)
        logits = predict(net, x)
        loss = F.binary_cross_entropy_with_logits(
            logits, y, weight=x, pos_weight=x.new_tensor(2.0), reduction="sum"
        ) / x.sum().clamp_min(1)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


def predict(net, x):
    return F.interpolate(
        net(x[:, None]), size=x.shape[-2:], mode="bilinear", align_corners=False
    )[:, 0]


def areas(images, cut):
    return np.concatenate([objects((chroma(im) > cut).astype("B"))[1] for im in images])


@torch.no_grad()
def segment(im, cut, side, maximum, net):
    pts, sizes, labels, ids = objects((chroma(im) > cut).astype("B"))
    mask = np.zeros(labels.shape, bool)
    for pt, size, i in zip(pts, sizes, ids, strict=True):
        if size <= maximum:
            continue
        x, y = np.rint(pt).astype(int) - side // 2
        a, b = max(0, x), max(0, y)
        region = labels[b : y + side, a : x + side] == i
        crop = np.zeros((side, side), "f")
        window = np.s_[b - y : b - y + region.shape[0], a - x : a - x + region.shape[1]]
        crop[window] = region
        result = net(crop)
        mask[b : y + side, a : x + side] |= region & result[window]
    return len(ids), resize(mask, im.shape[:2])


def templates(bank):
    mean = bank.mean(0).numpy()
    side = len(mean)
    center = ((side - 1) / 2,) * 2
    result = []
    for angle in range(0, 360, 5):
        rotation = cv.getRotationMatrix2D(center, angle, 1)
        core = cv.warpAffine(mean, rotation, (side, side)) > 0.5
        rim = cv.dilate(core.astype("B"), np.ones((3, 3), "B")) > 0
        weights = core.astype("f") / core.sum() - (rim & ~core).astype("f") / rim.sum()
        result.append((core, weights.astype("f")))
    return result


def remainder(crop, bank):
    side = len(crop)
    pad = side // 2
    padded = np.pad(crop, pad)
    best = -np.inf
    for core, weights in bank:
        score = cv.matchTemplate(padded, weights, cv.TM_CCORR)
        _, peak, _, (x, y) = cv.minMaxLoc(score)
        if peak > best:
            best = peak
            matched = np.zeros_like(padded, bool)
            matched[y : y + side, x : x + side] = core
    return ~matched[pad : pad + side, pad : pad + side]


def classifier(net):
    def apply(crop):
        return predict(net, torch.from_numpy(crop[None]))[0].numpy() > 0

    return apply
