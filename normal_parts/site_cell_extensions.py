"""Learn to recognize deformed extensions of moving components from synthetic edits."""

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .site_cell_surfaces import quantize


def ends(im, table, scale):
    """Inspect both directions of the principal axis. Preserve the inverse mapping."""
    mask = np.uint8(table[quantize(im, 32)] > 0.5)
    _, labels, stats, centers = cv.connectedComponentsWithStats(mask)
    y, x = np.mgrid[-27:28, 12:65]
    area = stats[:, 4] / scale**2
    for i in np.flatnonzero((area > 450) & (area < 760)):
        left, top, w, h, _ = stats[i]
        xy = np.column_stack(
            np.where(labels[top : top + h, left : left + w] == i)[::-1]
        )
        axis = np.linalg.eigh(np.cov(xy.T))[1][:, -1]
        for direction in (axis, -axis):
            grid = (
                np.stack(
                    [
                        x * direction[0] - y * direction[1],
                        x * direction[1] + y * direction[0],
                    ],
                    2,
                )
                * scale
                + centers[i]
            )
            patch = cv.remap(im, grid.astype("f"), None, cv.INTER_LINEAR)
            yield patch, centers[i], direction


def features(a):
    a = a[:, 3:-3, 5:49]
    b, _, r = a.astype("f").transpose(3, 0, 1, 2)
    return torch.tensor(
        np.stack(
            [
                np.clip((r - b - 10) / 40, 0, 1),
                np.clip((r - 35) / 100, 0, 1),
                np.clip((r - b - 10) / 40, 0, 1) * (r - b < 120),
            ],
            1,
        ).copy()
    )


def fit(train, seed=42, steps=420):
    rng = np.random.default_rng(seed)
    red = train[:, :, :, 2].astype("f")
    b = train[:, :, :, 0].astype("f")
    strength = np.clip(red - b - 10, 0, 45)
    valid = ((strength[:, 21:34, 13:36].max(1) > 12).sum(1) > 19) & (
        (red[:, 16:39, 12:36] < 50).mean((1, 2)) > 0.60
    )
    pos = np.where(valid)[0]
    if len(pos) < 32:
        return None
    # Find where the recurring narrow ridge fades into its surroundings.
    profile = np.median((red[pos] - b[pos])[:, 21:34].max(1), axis=0)
    cutoff = 0.6 * np.median(profile[13:36])
    stops = np.flatnonzero(profile[30:] < cutoff)
    if not len(stops):
        return None
    extent = 12 + 30 + int(stops[0])
    x = features(train)
    y0, x0 = np.mgrid[:55, :53].astype("f")

    def bent(a):
        t = rng.uniform(10, 30)
        if rng.random() < 0.35:
            a = a.copy()
            a[:, int(t) :] = np.median(a[14:20, 12:28], axis=(0, 1))
            return a
        slope = rng.choice([-1, 1]) * rng.uniform(0.35, 1.7)
        dx = np.maximum(0, x0 - t)
        y = y0 - slope * dx
        return cv.remap(
            a,
            (x0 + dx * (np.hypot(slope, 1) - 1)).astype("f"),
            y.astype("f"),
            cv.INTER_LINEAR,
            borderMode=cv.BORDER_REFLECT,
        )

    aug = features(np.stack([bent(train[i]) for i in rng.choice(pos, 2400)]))
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = nn.Sequential(
            nn.Conv2d(3, 8, 5, 2, 2),
            nn.SiLU(),
            nn.Conv2d(8, 12, 3, 2, 1),
            nn.SiLU(),
            nn.Conv2d(12, 16, 3, 2, 1),
            nn.SiLU(),
            nn.Flatten(),
            nn.Linear(16 * 7 * 6, 1),
        )
        opt = torch.optim.AdamW(model.parameters(), lr=0.004)
        targets = torch.arange(64) >= 32
        for _ in range(steps):
            batch = torch.cat(
                [x[torch.randint(len(x), (32,))], aug[torch.randint(len(aug), (32,))]]
            )
            out = model(batch).ravel()
            loss = nn.functional.binary_cross_entropy_with_logits(out, targets.float())
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model, extent


def predict(model, a):
    with torch.no_grad():
        return np.concatenate(
            [
                model(features(z)).flatten().numpy()
                for z in np.array_split(a, len(a) // 128 + 1)
            ]
        )


def paths():
    params = np.array(
        [
            (ang, start, bend)
            for ang in np.arange(-8, 9, 2)
            for start in range(2, 27, 3)
            for bend in np.arange(-90, 91, 6)
        ]
    )
    t = np.arange(34, dtype="f")
    ang, start, bend = params.T[:, :, None]
    phi = np.deg2rad(ang)
    theta = np.deg2rad(ang + bend)
    dx = np.minimum(t, start)
    dy = np.maximum(0, t - start)
    x = 10 + np.cos(phi) * dx + np.cos(theta) * dy
    y = 27 + np.sin(phi) * (dx + 21) + np.sin(theta) * dy
    return params, np.stack([x, y], 2).astype("f")


def trace(a, bank):
    params, grid = bank
    b, _, r = cv.split(a.astype("f"))
    v = (
        np.clip((r - b - 10) / 26, 0, 1)
        * np.clip((r - 42) / 35, 0, 1)
        * np.clip((125 - r + b) / 35, 0, 1)
    )
    v *= np.clip((140 - b) / 40, 0, 1)
    v = cv.GaussianBlur(v, (3, 3), 0.65)
    dark = cv.blur(np.float32(r < 55), (9, 9))
    v *= np.clip(dark / 0.46, 0, 1)
    z = cv.remap(v, grid, None, cv.INTER_LINEAR)
    score = np.cumsum(z - 0.36, 1) - np.abs(params[:, 2:]) * 0.012
    straight = score[params[:, 2] == 0].max()
    i, end = np.unravel_index(score.argmax(), score.shape)
    return score[i, end] - straight, straight, params[i], end, grid[i], z[i]


def outline(record, shape, scale, bank, extent, *, centerline=None):
    """Mark both observed and expected locations after a break or bend."""
    patch, center, axis = record
    gain, straight, (angle, start, bend), end, grid, z = trace(patch, bank)
    normal = np.array([-axis[1], axis[0]])
    expected = center + np.arange(22, extent)[:, None] * axis * scale
    if centerline is not None:
        from .site_cell_centerline import offsets

        expected += scale * offsets(centerline, patch, extent)[:, None] * normal
    mask = np.zeros(shape, "B")

    def draw(points):
        cv.polylines(
            mask, [np.rint(points).astype("i")], False, 1, max(1, round(4 * scale))
        )

    if (
        gain > 1.5
        and straight > 2
        and abs(bend) >= 12
        and abs(angle + bend) >= 12
        and end >= 15
        and z[:8].mean() > 0.5
        and z[8 : end + 1].mean() > 0.5
    ):
        observed = center + scale * (
            (grid[:, 0:1] + 12) * axis + (grid[:, 1:2] - 27) * normal
        )
        draw(observed[start // 2 : end + 1])
        draw(expected[start // 2 :])
    else:
        # A visible stub followed by a dark gap supports a missing extension.
        strip = patch[22:33, 11:39, 2].max(0) > 60
        if strip.sum() > 22 or not strip[:5].any():
            return None
        cut = np.flatnonzero(~strip)[0]
        if cut < 1 or cut > 22 or strip[cut:].mean() > 0.3:
            return None
        draw(expected[cut:])
    return mask.astype(bool)


def score_views(model, patches, reflect):
    scores = predict(model, patches)
    if reflect:
        scores = (scores + predict(model, patches[:, ::-1])) / 2
    return scores


def review(images, table, typical, seed, skip, *, centerline=False):
    train, val, test = images
    scale = max(1, round(np.sqrt(typical) / 4)) / 6

    def collect(ims):
        return [patch for im in ims for patch, _, _ in ends(im, table, scale)]

    patches = collect(train[::5])
    if not patches:
        return {}
    trained = fit(np.stack(patches), seed)
    if trained is None:
        return {}
    model, extent = trained
    validation = collect(val)
    if not validation:
        return {}
    predictor = None
    if centerline:
        from . import site_cell_centerline

        predictor = site_cell_centerline.fit(np.stack(patches), seed)
    limit = max(0, float(score_views(model, np.stack(validation), centerline).max()))
    bank = paths()
    changes = {}
    for i, im in enumerate(test):
        if i in skip:
            continue
        samples = list(ends(im, table, scale))
        if not samples:
            continue
        scores = score_views(model, np.stack([a[0] for a in samples]), centerline)
        for j in np.argsort(-scores):
            if scores[j] <= limit:
                break
            result = outline(
                samples[j], im.shape[:2], scale, bank, extent, centerline=predictor
            )
            if result is not None:
                changes[i] = result
                break
    return changes
