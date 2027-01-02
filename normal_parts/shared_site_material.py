"""Learn unusual component colors against the normal local background."""

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .shared_field_regions import resize
from .shared_mobile_sites import chroma
from .shared_pigment import colors, palette


def reference(images):
    return palette(images), np.median(np.stack(images), axis=0).astype("B")


def maps(image, ref):
    lookup, bg = ref
    gap = np.log1p(lookup[:, colors(image)]).transpose(1, 2, 0)
    diff = cv.absdiff(image, bg).astype("f") / 128
    local = cv.absdiff(image, cv.blur(image, (7, 7))).astype("f") / 64
    raw = np.concatenate([image.astype("f") / 128, diff, local, gap], axis=-1)
    return np.concatenate([raw, cv.blur(raw, (5, 5))], axis=-1)


def repaint(im, cut, rng):
    core = resize(chroma(im) > cut, im.shape[:2])
    alpha = cv.GaussianBlur(core.astype("f"), (5, 5), 0.9)[..., None]
    color = rng.uniform(0, 255, 3)
    intensity = im.mean(2, keepdims=True)
    tint = color + (intensity - np.mean(intensity[core])) * 0.4
    return np.clip(im * (1 - alpha) + tint * alpha, 0, 255).astype("B"), core


@torch.random.fork_rng(devices=[])
def train(images, ref, cut, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    good = []
    changed = []
    for im in images:
        painted, core = repaint(im, cut, rng)
        indices = rng.choice(np.flatnonzero(core), 512)
        bg = rng.choice(np.flatnonzero(~core), 512)
        x = maps(im, ref).reshape(core.size, -1)
        good.append(x[np.r_[indices, bg]])
        changed.append(maps(painted, ref).reshape(core.size, -1)[indices])
    x = torch.from_numpy(np.concatenate(good + changed))
    y = (torch.arange(len(x)) >= sum(map(len, good))).float()
    net = nn.Sequential(
        nn.Linear(x.size(1), 32),
        nn.SiLU(),
        nn.Linear(32, 16),
        nn.SiLU(),
        nn.Linear(16, 1),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    for _ in range(450):
        ids = torch.randint(len(x), (1024,))
        loss = nn.functional.binary_cross_entropy_with_logits(
            net(x[ids]).flatten(), y[ids]
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


@torch.no_grad()
def scores(im, ref, net):
    x = maps(im, ref)
    logits = net(torch.from_numpy(x)).squeeze(-1)
    return {"palette": x[:, :, 9], "learned": logits.sigmoid().numpy()}


def peak(x):
    return float(cv.blur(x, (7, 7)).max())


def outline(x, limit):
    smooth = cv.blur(x, (7, 7))
    if smooth.max() <= limit:
        return np.zeros_like(x, bool)
    support = cv.blur(x, (3, 3)) > limit * 0.5
    _, labels = cv.connectedComponents(support.astype("B"))
    seeds = np.unique(labels[smooth > limit])
    return np.isin(labels, seeds[seeds > 0])
