"""Find unusual center and surround colors on otherwise unmarked products."""

import cv2 as cv
import numpy as np
import torch
from scipy.spatial import cKDTree


def candidates(im):
    """Summarize locally distinctive patches at three scales, without product coordinates."""
    small = cv.resize(im, None, fx=0.25, fy=0.25, interpolation=cv.INTER_AREA).astype(
        "f"
    )
    h, w = small.shape[:2]
    out = []
    for r in (2, 4, 8):
        core = cv.blur(small, (r + 1, r + 1))
        size = 4 * r + 1

        def ring(x, size=size, r=r):
            return (
                cv.blur(x, (size, size)) * size**2
                - cv.blur(x, (2 * r + 1, 2 * r + 1)) * (2 * r + 1) ** 2
            ) / (size**2 - (2 * r + 1) ** 2)

        avg = ring(small)
        sd = np.sqrt(np.maximum(ring(small**2) - avg**2, 0))
        diff = core - avg
        strength = np.sqrt(np.sum((diff / (sd + 10)) ** 2, axis=2))
        y, x = np.where(
            (strength >= cv.dilate(strength, np.ones((r * 2 + 1, r * 2 + 1), "B")))
            & (strength > 0)
        )
        ix = np.argsort(-strength[y, x])[:48]
        y = y[ix]
        x = x[ix]
        out.append(
            np.column_stack(
                [
                    x,
                    y,
                    np.full(len(x), r),
                    strength[y, x],
                    core[y, x],
                    avg[y, x],
                    sd[y, x],
                    cv.blur(abs(small - core), (r + 1, r + 1))[y, x],
                    x / w,
                    y / h,
                ]
            ).astype("f")
        )
    return np.vstack(out)


def fit(train, seed):
    """Learn whether the center color fits its surrounding texture and position."""
    nn = torch.nn

    def features(v):
        return np.column_stack([v[:, 4:16] / 64, v[:, 16:] * 3, v[:, 2] / 4]).astype(
            "f"
        )

    a = torch.from_numpy(features(train))
    mu = a.mean(0)
    sd = a.std(0).clip(min=0.15)
    a = (a - mu) / sd
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = nn.Sequential(
            nn.Linear(a.shape[1], 48),
            nn.SiLU(),
            nn.Linear(48, 24),
            nn.SiLU(),
            nn.Linear(24, 1),
            nn.Flatten(0),
        )
        opt = torch.optim.AdamW(model.parameters(), lr=0.004)
        for _ in range(600):
            x = a[torch.randint(len(a), (256,))]
            y = x.clone()
            y[:, :3] = x[torch.randperm(len(x)), :3]
            loss = nn.functional.softplus(torch.cat([model(x), -model(y)])).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()

    @torch.no_grad()
    def pred(v):
        return model((torch.from_numpy(features(v)) - mu) / sd).numpy()

    return pred


def outline(im, row):
    x, y, r = row[:3].astype(int)
    xy = (min(4 * x + 2, im.shape[1] - 1), min(4 * y + 2, im.shape[0] - 1))
    a, b = row[4:7], row[7:10]
    delta = a - b
    z = (im.astype("f") - b) @ delta
    m = z > 0.5 * (delta @ delta)
    grid = np.ogrid[: m.shape[0], : m.shape[1]]
    m &= (grid[0] - xy[1]) ** 2 + (grid[1] - xy[0]) ** 2 <= (8 * r) ** 2
    _, lab = cv.connectedComponents(m.astype("B"))
    q = lab[xy[1], xy[0]]
    return (lab == q) & m


def distance(tree, rows):
    return tree.query(rows[:, 4:10], k=3, eps=0.05)[0].mean(1)


def weighted(raw, logits):
    return raw * np.sqrt(torch.from_numpy(logits).sigmoid().numpy())


def reference(train, validation):
    """Hold back complete photos when estimating healthy neighbor distances."""
    bank = [candidates(im) for im in train]
    if len(bank) < 5 or any(len(x) < 3 for x in bank):
        raise ValueError(
            "Need five healthy photos with at least three candidate regions each"
        )
    folds = [
        np.vstack([bank[i] for i in ids])
        for ids in np.array_split(np.arange(len(bank)), 5)
    ]
    raw = []
    for i, fold in enumerate(folds):
        others = np.vstack(folds[:i] + folds[i + 1 :])
        raw.append(distance(cKDTree(others[:, 4:10]), fold))
    rows = np.vstack(folds)
    tree = cKDTree(rows[:, 4:10])
    val = np.vstack([candidates(im) for im in validation])
    vd = distance(tree, val)
    return tree, rows, val, np.concatenate(raw), vd


def learn(train, validation, seeds):
    return fit_reference(reference(train, validation), seeds)


def fit_reference(bank, seeds):
    tree, rows, val, td, vd = bank
    models = {}
    for seed in seeds:
        net = fit(rows, seed)
        limit = max(weighted(td, net(rows)).max(), weighted(vd, net(val)).max())
        models[seed] = (net, limit)
    return tree, models, max(td.max(), vd.max())


NAMES = ("color_pair_distance", "color_pair")


def options(model, seed, image, prior):
    """Compare distance alone with learned weighting, preserving previous alarms."""
    if prior.any():
        return [prior, prior]
    tree, models, raw_limit = model
    net, limit = models[seed]
    rows = candidates(image)
    if not len(rows):
        return [prior, prior]
    raw = distance(tree, rows)
    return [
        outline(image, rows[scores.argmax()]) if scores.max() > threshold else prior
        for scores, threshold in ((raw, raw_limit), (weighted(raw, net(rows)), limit))
    ]
