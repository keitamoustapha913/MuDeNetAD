"""Learn patch consistency relative to discovered mobile landmarks."""

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .site_assortment import deviation
from .site_crowd import interiorvec, locate

METHODS = (
    "overlap",
    "appearance_only",
    "relative_net",
    "relative_memory",
    "relative_joint",
    "relative_fallback",
)


def patches(im):
    f = im.astype("f")
    g = cv.cvtColor(f, cv.COLOR_BGR2GRAY)
    a = g - cv.GaussianBlur(g, (5, 5), 1)
    b = g - cv.blur(g, (11, 11))
    h = cv.cvtColor(f, cv.COLOR_BGR2HSV)[:, :, 1] * 100
    raw = np.dstack([f, h, abs(a), abs(b), abs(h - cv.blur(h, (11, 11)))])
    return np.dstack([cv.blur(raw, (k, k))[2::4, 2::4] for k in (9, 25)])


def matrix(images, pts, pool):
    roi = pool.part[2::4, 2::4]
    xy = np.argwhere(roi)[:, ::-1] * 4 + 2

    def feat(im, row):
        dist = (
            np.linalg.norm(xy[:, None] - row[None, :, :2], axis=2).min(1) / pool.radius
        )
        return np.column_stack([patches(im)[roi], dist.clip(0, 1.8)]).astype("f")

    return np.stack([feat(im, row) for im, row in zip(images, pts, strict=True)])


def fit(x, seed):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = nn.Sequential(
            nn.Linear(15, 48), nn.SiLU(), nn.Linear(48, 32), nn.SiLU(), nn.Linear(32, 1)
        )
        optim = torch.optim.AdamW(net.parameters(), lr=0.005)
        for step in range(800):
            a = x[torch.randint(len(x), (512,))]
            b = a.clone()
            b[:256, :14] += torch.randn(256, 14) * torch.rand(256, 1) * 0.7
            b[256:, 14] = a[:256, 14]
            logits = net(torch.cat([a, b])).flatten()
            loss = nn.functional.binary_cross_entropy_with_logits(
                logits, torch.arange(1024).ge(512).float()
            )
            optim.zero_grad()
            loss.backward()
            optim.step()
        return net.eval()


def eligible(mix, im, row, area):
    crowd = mix.crowd
    active = row[row[:, 2] > crowd.limit]
    if len(active) != mix.layouts.shape[1]:
        return False
    if not area:
        return True
    if area != crowd.part.sum():
        return False
    features = interiorvec(im, active, crowd.radius).astype("f")
    gap = deviation(mix.net, (features - mix.center) / mix.scale, mix.expected)
    return gap <= mix.healthy


def outline(grid, limit, shape):
    peak = grid.max()
    if peak <= limit:
        return None
    return cv.resize(grid, shape[::-1]) > max(limit * 0.35, peak * 0.25)


def responses(x, seed):
    mean = x.mean(0)
    scale = x.std(0).clip(1e-5)
    z = (x - mean) / scale
    model = fit(torch.from_numpy(z), seed)
    z[:, -1] = 0
    control = fit(torch.from_numpy(z), seed)
    scale = scale.copy()
    scale[-1] /= 3
    rng = np.random.default_rng(seed)
    bank = (x / scale)[rng.choice(len(x), min(50000, len(x)), replace=False)]
    cv.setRNGSeed(seed)
    tree = cv.flann_Index(bank, {"algorithm": 1, "trees": 3})
    normal = x.std(0).clip(1e-5)

    @torch.no_grad()
    def score(y):
        features = torch.from_numpy((y - mean) / normal)
        relative = nn.functional.softplus(model(features)).numpy()[:, 0]
        features[:, -1] = 0
        plain = nn.functional.softplus(control(features)).numpy()[:, 0]
        memory = tree.knnSearch(y / scale, 1, params={"checks": 12})[1][:, 0]
        return plain, relative, memory

    return score


def review(mix, train, val, test, groups, seed, previous, truth):
    pool = mix.crowd
    k = mix.layouts.shape[1]
    t, v, p = groups
    roi = pool.part[2::4, 2::4]
    result = {name: list(previous) for name in METHODS[1:]}
    if not roi.any():
        return result
    x = matrix(train[::4], t[::4, :k], pool).reshape(-1, 15)
    score = responses(x, seed)

    def maps(im, row):
        y = matrix([im], [row[:k]], pool)[0]
        fields = np.zeros((3, *roi.shape), "f")
        fields[:, roi] = score(y)
        return [cv.blur(q, (5, 5)) for q in fields]

    limits = np.max(
        [[q.max() for q in maps(im, row)] for im, row in zip(val, v, strict=True)],
        axis=0,
    )
    for i, (im, row, prior, target) in enumerate(
        zip(test, p, previous, truth, strict=True)
    ):
        if not eligible(mix, im, row, prior[2]):
            continue
        masks = [
            outline(q, limit, pool.part.shape)
            for q, limit in zip(maps(im, row), limits, strict=True)
        ]
        # Use the network to narrow broad warnings and the memory to recover additional misses.
        masks.append(masks[1] if prior[2] or masks[2] is None else masks[2])
        masks.append(masks[-1] if masks[-1] is not None else masks[2])
        for rows, mask in zip(result.values(), masks, strict=True):
            if mask is not None:
                rows[i] = (*prior[:2], mask.sum(), prior[3], (mask & target).sum())
    return result


def extend(root, previous, models):
    from localization_metrics import load_mask

    from .data import load_normals, read

    result = {s: dict.fromkeys(METHODS, v["overlap"]) for s, v in previous.items()}
    if not models:
        return result
    train = load_normals(root / "train/good")
    val = load_normals(root / "validation/good")
    paths = sorted(root.glob("test/*/*.png"))
    test = np.stack([read(p) for p in paths])
    truth = [
        load_mask(root, p.parent.name, p, im.shape[:2])
        if p.parent.name != "good"
        else np.zeros(im.shape[:2], bool)
        for p, im in zip(paths, test, strict=True)
    ]
    for s, mix in models.items():
        groups = [locate(mix.crowd.detector, ims) for ims in (train, val, test)]
        result[s].update(
            review(mix, train, val, test, groups, s, previous[s]["overlap"], truth)
        )
    return result
