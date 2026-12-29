"""Use normal endpoint identity to distinguish missing attachments from short parts."""

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .site_end_surface import endpoint


def anchors(pairs, scale):
    p, q = pairs[:, 0], pairs[:, 1]
    u = (q - p) / np.linalg.norm(q - p, axis=1)[:, None]
    return np.stack((p + 0.65 * scale * u, q), 1)


def patches(im, pair, scale):
    p, q = pair[:, 0], pair[:, 1]
    axis = (q - p) / np.linalg.norm(q - p, axis=1)[:, None]
    y, x = np.mgrid[-28:29, -54:65]
    g = (
        p[:, None, None]
        + (
            x[..., None] * axis[:, None, None]
            + y[..., None] * axis[:, None, None, ::-1] * [1, -1]
        )
        * scale
        / 20
    )
    return cv.remap(
        cv.cvtColor(im, cv.COLOR_BGR2GRAY),
        g.reshape(-1, len(x[0]), 2).astype("f"),
        None,
        cv.INTER_LINEAR,
    ).reshape(len(p), *x.shape)


def examples(images, pairs, scale):
    def views(reverse):
        return np.concatenate(
            [
                patches(im, anchors(pair[:, ::-1] if reverse else pair, scale), scale)
                for im, pair in zip(images, pairs, strict=True)
            ]
        )

    return np.concatenate((views(False), views(True)))


@torch.random.fork_rng(devices=[])
def fit(train, seed, steps=140):
    torch.manual_seed(seed)
    net = nn.Sequential(
        nn.Conv2d(1, 8, 5, 2),
        nn.SiLU(),
        nn.Conv2d(8, 16, 3, 2),
        nn.SiLU(),
        nn.Conv2d(16, 16, 3, 2),
        nn.SiLU(),
        nn.AdaptiveAvgPool2d((3, 4)),
        nn.Flatten(),
        nn.Linear(192, 2),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    data = torch.tensor(train).float() / 128 - 1
    for _ in range(steps):
        a = data[torch.randint(len(data) // 2, (32,))]
        a[16:32] = data[len(data) // 2 + torch.randint(len(data) // 2, (16,))]
        t = torch.eye(2, 3)[None].repeat(len(a), 1, 1)
        t[:, :, 2] = (torch.rand(len(a), 2) - 0.5) * 0.28
        size = (len(a), 1, 57, 119)
        a = nn.functional.grid_sample(
            a[:, None],
            nn.functional.affine_grid(t, size, align_corners=False),
            align_corners=False,
            padding_mode="border",
        )
        logits = net(a[:, :, :, 23:92])
        loss = nn.functional.cross_entropy(
            logits, torch.arange(2).repeat_interleave(16)
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


@torch.no_grad()
def score(net, a):
    z = (
        net(torch.tensor(a.reshape(-1, 57, 119)[:, None, :, 23:92]).float() / 128 - 1)
        .numpy()
        .reshape(-1, 2, 2)
    )
    return z[:, :, 1] - z[:, :, 0]


def outline(shape, patch, axis, origin, scale, stop, width):
    # Locate the transition into the remaining part, then project the absent end.
    profile = patch[20:37].mean(0)
    edge = np.diff(cv.GaussianBlur(profile, (1, 7), 2).ravel())[25:65].argmax() + 25
    unit = axis / np.linalg.norm(axis)
    step = scale / 20
    start = origin + (edge - 54) * step * unit
    end = start - (2 * stop + 8) * step * unit
    side = unit[::-1] * [1, -1] * (width / 2 + 5) * step
    corners = np.array([start + side, start - side, end - side, end + side])
    mask = np.zeros(shape, "B")
    cv.fillConvexPoly(mask, np.rint(corners).astype("i"), 1)
    return mask > 0


def train_review(images, pairs, detector, seed):
    scale, patterns = detector[3:5]
    stop = endpoint(patterns)
    if stop is None:
        return None
    width = np.median([p[:, :stop].sum(0) for p in patterns])
    lengths = np.linalg.norm(pairs[:, :, 1] - pairs[:, :, 0], axis=2)
    expected = np.rint(np.median(lengths, axis=0) / scale * 10 - 1.5).astype(int)
    gap = np.ptp(expected)
    if gap <= stop:
        return None
    net = fit(examples(images, pairs, scale), seed)

    def review(im, record):
        # Look for one shortened part, with a deficit smaller than a class change.
        order = record[1][:2].argsort()
        deficit = expected - record[1][:2][order]
        if abs(deficit.min()) > gap / 5 or not stop <= deficit.max() <= gap * 0.8:
            return None
        k = order[deficit.argmax()]
        pair = record[2][:2, 24][:, [5, 25]]
        views = patches(im, pair, scale)
        if score(net, views)[0, k] <= 0:
            return None
        p, q = pair[k]
        return outline(im.shape[:2], views[k], q - p, p, scale, stop, width)

    return review
