"""Distill healthy color-based path detections into an intensity-only model."""

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .bridge import ends
from .site_span_path import extract


def features(strip, width):
    x = cv.cvtColor(strip, cv.COLOR_BGR2GRAY).astype("f") / 255.0
    gx, gy = (np.abs(cv.Sobel(x, cv.CV_32F, i, 1 - i)) for i in (0, 1))
    layers = []
    for scale in (0.6, 1.5, 3):
        length = 2 * round(width * scale / 2) + 1
        for height in (1, 2 * round(width / 2) + 1):
            kernel = (length, height)
            mean = cv.blur(x, kernel)
            layers.extend(
                [
                    mean,
                    np.maximum(cv.blur(x * x, kernel) - mean**2, 0) ** 0.5,
                    cv.blur(gx, kernel),
                    cv.blur(gy, kernel),
                ]
            )
    return np.stack(layers, -1)


def samples(bridge, train, seed):
    rng = np.random.default_rng(seed)
    rows = []
    for im in train[::3]:
        found = extract(bridge, im)
        if found is None:
            continue
        lo, mask = found
        strip = bridge.orient(im)[:, lo : lo + mask.shape[1]]
        x = features(strip, bridge.width)
        for group in (mask, ~mask):
            ids = np.flatnonzero(group)
            if len(ids):
                take = rng.choice(ids, 512)
                rows.append(
                    np.column_stack(
                        [x.reshape(-1, x.shape[2])[take], mask.ravel()[take]]
                    )
                )
    return np.vstack(rows) if rows else None


def fit(rows, seed, *, shuffle=False, steps=400):
    x = torch.from_numpy(rows)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = nn.Sequential(
            nn.Linear(x.shape[1] - 1, 32),
            nn.SiLU(),
            nn.Linear(32, 16),
            nn.SiLU(),
            nn.Linear(16, 1),
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.01)
        for _ in range(steps):
            batch = x[torch.randint(len(x), (1024,))]
            y = batch[:, -1:]
            if shuffle:
                y = y.roll(1, 0)
            loss = nn.functional.binary_cross_entropy_with_logits(net(batch[:, :-1]), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net.eval()


@torch.no_grad()
def components(bridge, im, net):
    frame = bridge.orient(im)
    boxes = ends(frame, bridge.cut, bridge.response)
    if len(boxes) != 2:
        return None
    lo = boxes[0][0] + boxes[0][2]
    hi = boxes[1][0]
    if hi - lo < bridge.gap * 0.75:
        return None
    x = features(frame[:, lo:hi], bridge.width)
    p = net(torch.from_numpy(x)).squeeze(-1).sigmoid().numpy()
    n, labels, stats, _ = cv.connectedComponentsWithStats((p > 0.5).astype("B"))
    if n == 1:
        return None
    idx = stats[1:, 2].argmax() + 1
    mask = labels == idx
    out = np.zeros(frame.shape[:2], bool)
    out[:, lo:hi] = mask
    span = stats[idx, 2] / (hi - lo)
    margin = bridge.width
    ids = [
        j
        for j, (x, _, w, _, _) in enumerate(stats)
        if j and x > margin and x + w < hi - lo - margin
    ]
    extra = np.zeros_like(out)
    if ids:
        extra[:, lo:hi] = labels == max(ids, key=lambda j: stats[j, 4])
    if bridge.axis:
        out, extra = out.T, extra.T
    return span, out, extra
