"""Self-supervised detection of smooth strips in variable texture."""

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .region_lines import bundles


def segments(im):
    a = cv.createLineSegmentDetector().detect(cv.cvtColor(im, cv.COLOR_BGR2GRAY))[0]
    if a is None:
        return np.empty((0, 4), "f")
    a = a.reshape(-1, 4)
    return a[np.linalg.norm(a[:, 2:] - a[:, :2], axis=1) > 18]


def length(a):
    return np.linalg.norm(a[:, 2:] - a[:, :2], axis=1)


def beam(im, a):
    d = a[:, 2:] - a[:, :2]
    u = d / length(a)[:, None]
    nor = np.stack([-u[:, 1], u[:, 0]], 1)
    xy = (
        a[:, None, None, :2]
        + d[:, None, None, :]
        * np.linspace(0.05, 0.95, 24, dtype="f")[None, :, None, None]
        + nor[:, None, None, :] * np.arange(-12, 13, dtype="f")[None, None, :, None]
    )
    z = (
        cv.remap(
            cv.cvtColor(im, cv.COLOR_BGR2GRAY),
            xy.reshape(-1, 25, 2),
            None,
            cv.INTER_LINEAR,
            borderMode=cv.BORDER_REFLECT,
        )
        .reshape(-1, 24, 25)
        .astype("f")
    )
    smooth = z.std(1)
    sides = np.minimum(smooth[:, :6].mean(1), smooth[:, -6:].mean(1))
    mid = smooth[:, 8:17].min(1)
    sharp = np.ptp(z.mean(1)[:, 8:17], axis=1)
    return np.column_stack((length(a), sides, mid, sharp))


def reference_lines(segs, shape):
    m = np.zeros(shape, "f")
    for lines in segs:
        a = np.zeros(shape, "B")
        cv.polylines(a, list(np.int32(lines.reshape(-1, 2, 2))), False, 1, 7)
        m += a
    return m / len(segs)


def persistence(ref, a):
    xy = (
        a[:, None, :2]
        + (a[:, 2:] - a[:, :2])[:, None, :]
        * np.linspace(0, 1, 24, dtype="f")[None, :, None]
    )
    return cv.remap(ref, xy, None, cv.INTER_LINEAR).mean(1)


def extend(a, b):
    z, _ = bundles(a.reshape(-1, 2, 2))
    return np.column_stack((b, z[:, 1]))


def train_lines(bt, seed):
    rng = np.random.default_rng(seed)
    base = np.concatenate(bt)
    if not len(base):
        return None
    texture = np.percentile(base[:, 1], 75)
    frequency = np.percentile(base[:, 4], 10)
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(6, 16), nn.SiLU(), nn.Linear(16, 1), nn.Flatten(0))

    def log(x):
        return np.log(x + [1, 1, 1, 1, 0.01, 1])

    pool = base[(base[:, 1] >= texture) & (base[:, 4] <= frequency)]
    if len(pool) < 32:
        return None
    raw = log(base)
    mu = raw.mean(0)
    sd = raw.std(0).clip(0.1)

    def inp(x):
        return torch.tensor((log(x) - mu) / sd, dtype=torch.float32)

    opt = torch.optim.AdamW(net.parameters(), lr=0.01)
    for i in range(400):
        b = base[rng.integers(len(base), size=256)].copy()
        b[:128] = pool[rng.integers(len(pool), size=128)]
        b[:128, 0] *= rng.uniform(1, 3, 128)
        b[:128, 5] = b[:128, 0] * rng.uniform(1.5, 4, 128)
        b[:128, 2] *= rng.uniform(0.1, 0.6, 128)
        score = net(inp(b))
        loss = nn.functional.softplus(torch.cat([-score[:128], score[128:]])).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()

    def response(x):
        with torch.no_grad():
            z = net(inp(x)).numpy()
            z[(x[:, 4] > frequency) | (x[:, 1] < texture)] = -100
            return z

    return response


def outline(a, j, shape):
    p = a.reshape(-1, 2, 2)
    origin = p[j, 0]
    unit = (p[j, 1] - origin) / length(a)[j]
    normal = np.array([-unit[1], unit[0]])
    lateral = (p - origin) @ normal
    delta = p[:, 1] - p[:, 0]
    valid = (abs(lateral).max(1) < 8) & (abs(delta @ unit) > 0.985 * length(a))
    along = (p - origin) @ unit
    lo, hi = 0, length(a)[j]
    for _ in range(len(p)):
        keep = valid & (along.min(1) <= hi + 16) & (along.max(1) >= lo - 16)
        bounds = along[keep].min(), along[keep].max()
        if bounds == (lo, hi):
            break
        lo, hi = bounds
    edges = lateral[keep]
    left, right = np.percentile(edges, [5, 95])
    mid = (left + right) / 2
    radius = max(1.5, (right - left) / 2)
    corners = [
        origin + u * unit + (mid + v) * normal
        for u, v in [(lo, -radius), (hi, -radius), (hi, radius), (lo, radius)]
    ]
    mask = np.zeros(shape, "B")
    cv.fillConvexPoly(mask, np.int32(np.round(corners)), 1)
    return mask > 0


def describe(im, lines, ref):
    if not len(lines):
        return np.empty((0, 6), "f")
    return extend(lines, np.column_stack([beam(im, lines), persistence(ref, lines)]))


def learn(train, val, seeds):
    lines = [segments(im) for im in train]
    ref = reference_lines(lines, train.shape[1:3])
    base = [describe(im, a, ref) for im, a in zip(train, lines, strict=True)]
    calibration = [describe(im, segments(im), ref) for im in val]
    models = {}
    for seed in seeds:
        with torch.random.fork_rng(devices=[]):
            net = train_lines(base, seed)
        if net is not None:
            limit = max(0.0, float(net(np.concatenate(base + calibration)).max()))
            models[seed] = (net, limit)

    def inspect(im):
        a = segments(im)
        x = describe(im, a, ref)
        out = {s: np.zeros(im.shape[:2], bool) for s in seeds}
        if len(a):
            for s, (net, limit) in models.items():
                scores = net(x)
                if scores.max() > limit:
                    out[s] = outline(a, scores.argmax(), im.shape[:2])
        return out

    return inspect


def supplement(inspect, image, previous, route):
    """Keep existing masks across fits, including inventory or relationship alarms."""
    if route != "spatial" or all(m.any() for m in previous.values()):
        return previous
    proposals = inspect(image)
    return {s: m if m.any() else proposals[s] for s, m in previous.items()}
