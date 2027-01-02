"""Learn to outline missing material from erased patches of normal products."""

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .data import read


def gray(p):
    im = read(p)
    return cv.resize(
        cv.cvtColor(im, cv.COLOR_BGR2GRAY),
        None,
        fx=0.5,
        fy=0.5,
        interpolation=cv.INTER_AREA,
    )


def data(r):
    t = sorted(r.glob("train/good/*.png"))[:96]
    v = sorted(r.glob("validation/good/*.png"))
    q = sorted(r.glob("test/*/*.png"))
    if len(t) != 96 or not v or not q:
        raise ValueError(
            "Expected 96 healthy training photos and nonempty validation and test sets"
        )
    imgs = np.stack(list(map(gray, t + v + q)))
    ref = np.percentile(imgs[:96], [10, 50, 90], axis=0).astype("B")
    return imgs, ref, len(v), q


def patches(imgs, ref, rng, n=768):
    h, w = imgs.shape[1:]
    y = rng.integers(0, h - 32 + 1, (n, 1, 1)) + np.arange(32)[None, :, None]
    x = rng.integers(0, w - 32 + 1, (n, 1, 1)) + np.arange(32)[None, None, :]
    a = imgs[rng.integers(len(imgs), size=(n, 1, 1)), y, x]
    return np.concatenate([ref[:, y, x].transpose(1, 0, 2, 3), a[:, None]], 1)


@torch.random.fork_rng(devices=[])
def fitcut(rows, seed, steps=600):
    torch.manual_seed(seed)
    x = torch.tensor(rows).float() / 128 - 1
    net = nn.Sequential(
        nn.Conv2d(4, 12, 3, padding=1),
        nn.SiLU(),
        nn.Conv2d(12, 12, 3, padding=2, dilation=2),
        nn.SiLU(),
        nn.Conv2d(12, 8, 3, padding=4, dilation=4),
        nn.SiLU(),
        nn.Conv2d(8, 1, 1),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    y, z = torch.meshgrid(torch.arange(32), torch.arange(32), indexing="ij")
    for _ in range(steps):
        a = x[torch.randint(len(x), (24,))]
        shape = (24, 1, 1)
        mask = (abs(y - torch.randint(32, shape)) < torch.randint(4, 20, shape)) & (
            abs(z - torch.randint(32, shape)) < torch.randint(4, 20, shape)
        )
        mask[:8] = False
        g = a[:, 3]
        fill = g.flatten(1).median(1).values[:, None, None] + 0.025 * torch.randn_like(
            g
        )
        target = mask & ((g - fill).abs() > 0.24) & ((a[:, 1] - fill).abs() > 0.24)
        a[:, 3] = torch.where(mask, fill, g)
        loss = nn.functional.binary_cross_entropy_with_logits(
            net(a)[:, 0], target.float(), pos_weight=torch.tensor(5.0)
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net


@torch.no_grad()
def predict(net, imgs, ref):
    for a in np.array_split(imgs, 1 + len(imgs) // 8):
        x = np.concatenate([np.broadcast_to(ref, (len(a), *ref.shape)), a[:, None]], 1)
        yield from net(torch.tensor(x).float() / 128 - 1)[:, 0].sigmoid().numpy()


def align(im, ref):
    pad = max(1, min(im.shape) // 16)
    corr = cv.matchTemplate(im, ref[pad:-pad, pad:-pad], cv.TM_CCOEFF_NORMED)
    u, v = cv.minMaxLoc(corr)[3]
    return u - pad, v - pad


def move(im, shift):
    return cv.warpAffine(
        im,
        np.float32([[1, 0, shift[0]], [0, 1, shift[1]]]),
        im.shape[::-1],
        borderMode=cv.BORDER_REPLICATE,
    )


def registered(imgs, ref):
    shifts = [align(im, ref[1]) for im in imgs]
    aligned = np.stack(
        [move(im, (-u, -v)) for im, (u, v) in zip(imgs, shifts, strict=True)]
    )
    template = np.percentile(aligned[:96], [10, 50, 90], axis=0).astype("B")
    return aligned, template, shifts


def evidence(field):
    n, labels = cv.connectedComponents((field > 0.5).astype("B"))
    # Sum only probability in excess of an even decision.
    mass = np.bincount(labels.ravel(), weights=(field - 0.5).ravel(), minlength=n)
    mass[0] = 0
    peak = cv.blur(field, (3, 3))
    strength = np.zeros(n)
    np.maximum.at(strength, labels, peak)
    strength[0] = 0
    return labels, mass, strength


def calibrated(fields, held):
    if not 0 < held < len(fields):
        raise ValueError("Separate healthy and query fields are required")
    limits = np.zeros(2)
    for field in fields[:held]:
        _, mass, peak = evidence(field)
        limits = np.maximum(limits, [mass.max(), peak.max()])
    out = []
    for field in fields[held:]:
        labels, mass, peak = evidence(field)
        out.append(((mass > limits[0]) & (peak > limits[1]))[labels])
    return limits, np.stack(out)
