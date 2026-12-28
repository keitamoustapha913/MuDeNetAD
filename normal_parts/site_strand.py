"""Learn a pixel outline from simulated strips in healthy images."""

import cv2 as cv
import numpy as np
import torch

from .site_thread import insert, inspect

NAMES = ("strand_trace", "strand_neural")


def frame(ends):
    u = ends[1] - ends[0]
    length = np.linalg.norm(u)
    u = u / length
    n = u[::-1] * [-1, 1]
    return ends.mean(0), u, n, length


def patch(im, ends):
    center, u, n, length = frame(ends)
    y, x = np.mgrid[-12:13, -64:65]
    xy = center + u * x[:, :, None] * (length + 48) / 128 + n * y[:, :, None]
    data = cv.remap(
        im, xy.astype("f"), None, cv.INTER_LINEAR, borderMode=cv.BORDER_REFLECT
    ).astype("f")
    a = (data - 128) / 64
    d = (data - cv.blur(data, (15, 1))) / 32
    return np.dstack([a, d, y / 12, x / 64]).transpose(2, 0, 1).astype("f"), xy


def example(im, rng):
    alt, ends, w = insert(im, rng)
    if rng.random() < 0.5:
        shade = im.copy()
        value = int(rng.integers(10, 100))
        cv.line(shade, *ends, [value] * 3, w, cv.LINE_AA)
        value = int(rng.integers(105, 225))
        cv.line(shade, *ends, [value] * 3, max(1, w // 4), cv.LINE_AA)
        alt = shade
    sigma = rng.uniform(0.25, 1.7)
    alt = cv.GaussianBlur(alt, (9, 9), sigma)
    center, u, n, length = frame(ends)
    observed = (
        ends
        + np.array([1, -1])[:, None] * rng.uniform(-6, 17, (2, 1)) * u
        + rng.normal(0, 1.3, (2, 1)) * n
    )
    data, xy = patch(alt, observed)
    v = xy - center
    dist = np.hypot(v @ n, np.maximum(0, abs(v @ u) - length / 2))
    target = np.clip(np.ceil(w / 2) + 1 - dist, 0, 1)
    return np.concatenate([data, target[None].astype("f")])


def fit(bank, seed, steps=400):
    nn = torch.nn
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = nn.Sequential(
            nn.Conv2d(8, 12, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(12, 12, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(12, 12, 3, padding=2, dilation=2),
            nn.SiLU(),
            nn.Conv2d(12, 1, 1),
        ).to(memory_format=torch.channels_last)
        opt = torch.optim.AdamW(net.parameters(), lr=0.008)
        for _ in range(steps):
            batch = bank[torch.randint(len(bank), (8,))]
            logit = net(batch[:, :-1].contiguous(memory_format=torch.channels_last))
            loss = nn.functional.binary_cross_entropy_with_logits(logit, batch[:, -1:])
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net.eval()


def axis(mask):
    pts = np.argwhere(mask)[:, ::-1].astype("f")
    c = pts.mean(0)
    dr = cv.fitLine(pts, cv.DIST_L2, 0, 0.01, 0.01).ravel()[:2]
    along = (pts - c) @ dr
    return c + np.array([along.min(), along.max()])[:, None] * dr


@torch.no_grad()
def probability(im, p, net):
    ends = axis(p)
    data, _ = patch(im, ends)
    prob = net(torch.from_numpy(data[None])).sigmoid()[0, 0].numpy()
    c, u, n, length = frame(ends)
    m = np.array([u * 128 / (length + 48), n])
    mat = np.column_stack([m, [64, 12] - m @ c])
    return cv.warpAffine(
        prob, mat, im.shape[1::-1], flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP
    )


def samples(train, rng):
    return torch.from_numpy(np.stack([example(im, rng) for im in train[::3]]))


def options(model, net, image, prior, paired):
    # A previous warning can hide an entire thin object in a much larger patch.
    if prior.any():
        ref, _, _, response, limit = model
        trace = inspect(response, limit, ref, image, np.zeros_like(prior))
    else:
        trace = paired
    if trace.sum() < 2:
        return [paired, paired]
    if prior.any():
        length = frame(axis(trace))[-1]
        if (
            prior.sum() > 25 * (length + 48)
            or prior.sum() <= trace.sum()
            or (prior & trace).sum() * 2 <= trace.sum()
        ):
            return [paired, paired]
    learned = probability(image, trace, net) > 0.5
    if not (learned & trace).any():
        learned = trace
    return [trace, learned]


def validation_dice(model, net, images, rng):
    """Report each detected synthetic strip, including detections with zero overlap."""
    ref, _, _, response, limit = model
    rows = []
    for im in images:
        altered, ends, width = insert(im, rng)
        truth = np.zeros(im.shape[:2], "B")
        cv.line(truth, *ends, 1, width)
        empty = np.zeros_like(truth, bool)
        paired = inspect(response, limit, ref, altered, empty)
        if paired.any():
            masks = options(model, net, altered, empty, paired)
            rows.append(
                [200 * (m & truth).sum() / (m.sum() + truth.sum()) for m in masks]
            )
    return np.asarray(rows).reshape(-1, 2)
