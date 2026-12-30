"""Find recurrent extents in freely oriented normal objects."""

import cv2 as cv
import numpy as np


def proposals(image, *, min_ratio=3):
    g = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    result = []
    for level in range(32, 240, 12):
        contours = cv.findContours(
            np.uint8(g > level), cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE
        )[0]
        for c in contours:
            if len(c) < 5:
                continue
            (x, y), (a, b), deg = cv.minAreaRect(c)
            if a < b:
                a, b = b, a
                deg += 90
            if (
                a < min_ratio * b
                or b < 6
                or a > max(g.shape) * 0.7
                or cv.contourArea(c) < a * 2
            ):
                continue
            result.append((a, b, x, y, np.deg2rad(deg), level))
    return np.array(result).reshape(-1, 6)


def frequency(rows, edge=640):
    sizes = np.arange(edge)
    hits = np.stack(
        [
            np.zeros(edge, bool)
            if not len(r)
            else (
                abs(sizes[:, None] - r[:, 0]) <= np.maximum(2, sizes[:, None] * 0.03)
            ).any(1)
            for r in rows
        ]
    )
    return hits.mean(0)


def modes(rows):
    f = frequency(rows)
    candidates = []
    for i in np.flatnonzero(f >= 0.8):
        d = max(4, round(0.12 * i))
        prominence = f[i] - max(f[i - d], f[min(i + d, len(f) - 1)])
        if prominence < 0.35:
            continue
        selected = np.concatenate(
            [r[abs(r[:, 0] - i) <= max(2, i * 0.03)] for r in rows]
        )
        freedom = 1 - abs(np.exp(2j * selected[:, 4]).mean())
        if freedom < 0.45:
            continue
        candidates.append((float(prominence * freedom), int(i)))
    chosen = []
    for _, i in sorted(candidates, reverse=True):
        if all(abs(i - j) > 0.15 * max(i, j) for j in chosen):
            chosen.append(i)
    return sorted(chosen)


def crops(image, rows, scale):
    """Align profiles at either end of each freely oriented proposal."""
    r = rows[(rows[:, 0] > 0.4 * scale) & (rows[:, 0] < 2.5 * scale)]
    r = np.repeat(r, 2, axis=0)
    r[1::2, 4] += np.pi
    direction = np.stack([np.cos(r[:, 4]), np.sin(r[:, 4])], 1)
    origin = r[:, 2:4] - direction * r[:, :1] / 2
    v, u = np.mgrid[-9:10, -4:53]
    side = direction[:, ::-1] * [1, -1]
    grid = (
        origin[:, None, None]
        + (direction[:, None, None] * u[..., None] + side[:, None, None] * v[..., None])
        * scale
        / 24
    )
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    x = (
        cv.remap(
            gray, grid.reshape(-1, len(u[0]), 2).astype("f"), None, cv.INTER_LINEAR
        ).reshape(len(r), *u.shape)
        if len(r)
        else np.empty((0, *u.shape))
    )
    return r, origin, direction, x.astype("f") / 128 - 1


def examples(view, expected):
    r, origin, _, x = view
    # Compare both orientations by how wide the foreground is near the start.
    width = x[:, :, 5:9].mean((1, 2))
    forward = width > width[np.arange(len(x)) ^ 1]
    matched = abs(r[:, :1] - expected).min(1) < expected.min() * 0.05
    positive = matched & forward
    if not positive.any():
        return None
    dist = np.linalg.norm(origin[:, None] - origin[positive], axis=2).min(1)
    return x[positive], x[dist > expected.min() * 0.3]


def learn(pairs, seed):
    import torch
    from torch import nn

    pos, neg = [torch.from_numpy(np.concatenate(z)) for z in zip(*pairs, strict=True)]
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        model = nn.Sequential(
            nn.Conv2d(1, 8, 3, 2, padding=1),
            nn.SiLU(),
            nn.Conv2d(8, 12, 3, 2, padding=1),
            nn.SiLU(),
            nn.Flatten(),
            nn.Linear(12 * 5 * 5, 1),
        )
        opt = torch.optim.AdamW(model.parameters(), lr=0.004)
        for _ in range(350):
            x = torch.cat([v[torch.randint(len(v), (64,))] for v in (pos, neg)])[
                :, None, :, :20
            ]
            x = x + 0.07 * torch.randn_like(x)
            pred = model(x).flatten()
            loss = (
                nn.functional.softplus(-pred[:64]).mean()
                + nn.functional.softplus(pred[64:]).mean()
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model.eval()


def consensus(view, net, scale):
    """Reward endpoints supported at several brightness thresholds."""
    import torch

    r, origin, direction, x = view
    if not len(r):
        return [], 0.0
    with torch.no_grad():
        scores = net(torch.from_numpy(x[:, None, :, :20])).flatten().numpy()
    tail = origin + direction * r[:, :1]
    near = np.linalg.norm(origin[:, None] - origin, axis=2) < 0.14 * scale
    same = near & (np.linalg.norm(tail[:, None] - tail, axis=2) < 0.14 * scale)
    votes = same @ np.clip(scores + 1, 0, 4)
    weight = scores + np.log1p(votes) * 2
    chosen = []
    for i in np.argsort(-weight):
        if any(
            min(
                np.linalg.norm(origin[i] - origin[j]),
                np.linalg.norm(r[i, 2:4] - r[j, 2:4]),
            )
            < scale * 0.36
            for j in chosen
        ):
            continue
        chosen.append(i)
        if len(chosen) == 4:
            break
    records = [(float(weight[i]), r[i, 0], origin[i], direction[i]) for i in chosen]
    return records, (weight, r, origin)


def confidence(result, expected, tol):
    records, raw = result
    if len(records) < 2:
        return 0.0
    weights, r, origin = raw
    best = sum(v[0] for v in records[:2])
    ids = [np.flatnonzero(abs(r[:, 0] - target) <= tol) for target in expected]
    if min(map(len, ids)) == 0:
        return max(0.0, records[1][0])
    a, b = ids
    distance = np.linalg.norm(origin[a, None] - origin[b], axis=2)
    plausible = weights[a, None] + weights[b]
    rival = plausible[distance > expected.min() * 0.36].max(initial=-np.inf)
    return float(max(0, min(records[1][0], best - rival)))


def repair(shape, records, expected, tolerance):
    from .axis_balance import intervals

    area = np.zeros(shape, "uint8")
    if len(records) < 2:
        return area.astype(bool)
    observed = np.array([v[1] for v in records[:2]])
    for i, a, b in intervals(observed, expected, tolerance):
        _, _, origin, d = records[i]
        side = d[::-1] * [1, -1] * expected.min() * 0.1
        corners = [
            origin + d * t + sign * side
            for t, sign in [(a, 1), (a, -1), (b, -1), (b, 1)]
        ]
        cv.fillConvexPoly(area, np.int32(np.rint(corners)), 1)
    return area.astype(bool)
