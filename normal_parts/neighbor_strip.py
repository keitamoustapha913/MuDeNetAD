"""Discover persistent separators along bisectors of neighboring normal landmarks."""

import cv2 as cv
import numpy as np
import torch
from scipy.spatial.distance import cdist
from torch import nn
from torch.nn import functional as F


def neighbors(centers):
    d = cdist(centers, centers)
    return [
        (i, j)
        for i in range(len(d))
        for j in range(i)
        if d[i, j] > 0 and not (np.maximum(d[i], d[j]) < d[i, j]).any()
    ]


def gray(image):
    return cv.cvtColor(image, cv.COLOR_BGR2GRAY)


def offset(im, template):
    pad = max(1, min(im.shape) // 16)
    scores = cv.matchTemplate(im, template[pad:-pad, pad:-pad], cv.TM_CCOEFF_NORMED)
    return np.array(cv.minMaxLoc(scores)[3]) - pad


def grid(mid, axis):
    cross = axis[::-1] * [1, -1]
    return np.float32(
        mid
        + np.linspace(-0.4, 0.4, 41)[:, None, None] * cross
        + np.arange(-60, 61)[None, :, None] * axis / 100
    )


def sample(im, coords):
    return (
        np.median(
            cv.remap(im, coords, None, cv.INTER_LINEAR, borderMode=cv.BORDER_REFLECT),
            axis=0,
        ).astype("f")
        / 255
    )


def discover(template, centers):
    strips = []
    for i, j in neighbors(centers):
        a, b = centers[[i, j]]
        best = None
        for angle in np.linspace(-0.2, 0.2, 11):
            u, v = np.cos(angle), np.sin(angle)
            axis = np.array([[u, -v], [v, u]]) @ (a - b)
            mid = (a + b) / 2
            profile = sample(template, grid(mid, axis))
            z = profile[42:79] - 0.5 * (profile[30:67] + profile[54:91])
            idx = np.abs(z).argmax()
            if best is None or abs(z[idx]) > best[0]:
                best = (abs(z[idx]), mid + axis * (idx - 18) / 100, axis)
        strips.append(best[1:])
    return strips


def profiles(im, template, strips):
    delta = offset(im, template)
    return np.stack(
        [sample(im, grid(mid + delta, axis)) for mid, axis in strips]
    ), delta


def windows(x):
    # Candidate centers span the projected bisector and two neighboring interiors.
    return torch.from_numpy(x).unfold(-1, 25, 1)[
        ..., np.array([48, 18, 78])[:, None] + np.arange(-6, 7), :
    ]


def fit(x, seed, shuffled=False):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = nn.Sequential(nn.Linear(25, 24), nn.SiLU(), nn.Linear(24, 1))
        opt = torch.optim.AdamW(net.parameters(), lr=0.025)
        data = windows(x).flatten(0, 1)
        labels = torch.tensor([1.0, 0.0, 0.0]).expand(len(data), -1)
        if shuffled:
            labels = labels.flatten()[
                torch.randperm(
                    labels.numel(), generator=torch.Generator().manual_seed(seed)
                )
            ].reshape_as(labels)
        for _ in range(250):
            ids = torch.randint(len(data), (128,))
            batch = data[ids]
            logits = net(batch - batch.mean(-1, keepdim=True)).squeeze(-1).amax(-1)
            loss = F.binary_cross_entropy_with_logits(logits, labels[ids])
            opt.zero_grad()
            loss.backward()
            opt.step()
        return net.eval()


@torch.no_grad()
def scores(x, model):
    w = windows(x)
    w = w - w.mean(-1, keepdim=True)
    if model is None:
        return w[..., 10:15].mean(-1).abs().amax(-1).numpy()
    return model(w).squeeze(-1).amax(-1).numpy()


def calibrate(v):
    low = v[:, :, 0].min(0)
    high = np.quantile(v[:, :, 1:].max(-1), 0.95, axis=0)
    return np.where(low > high, (low + high) * 0.5, -np.inf)


def support(train):
    profile = np.median(train, 0)[:, 48:73]
    strength = abs(profile - np.median(profile[:, [0, 1, -2, -1]], axis=1)[:, None])
    result = []
    for row in strength:
        peak = 8 + row[8:17].argmax()
        a = b = peak
        while a > 0 and row[a - 1] > 0.5 * row[peak]:
            a -= 1
        while b < 24 and row[b + 1] > 0.5 * row[peak]:
            b += 1
        result.append((a - 12.5, b - 11.5))
    return result


def project(shape, strips, widths, delta, flags):
    mask = np.zeros(shape, np.uint8)
    for (mid, axis), (a, b), flag in zip(strips, widths, flags, strict=True):
        if flag:
            edge = axis[::-1] * [1, -1] * 0.45
            ends = mid + delta + np.array([a, b])[:, None] * axis / 100
            poly = np.concatenate([ends + edge, ends[::-1] - edge])
            cv.fillConvexPoly(mask, np.rint(poly).astype("i"), 1)
    return mask.astype(bool)
