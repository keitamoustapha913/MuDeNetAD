"""Learn displaced thin extensions from normal aligned shapes and synthetic bends."""

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .site_piece import components, library, template

SIDE = 48


def geometry(train, count):
    t = template(train, count)
    if t is None:
        return None
    cut, size, fg, gray = t
    extra = library(fg, gray)[0][1]
    _, x = np.where(extra > 0.5)
    if len(x) < 8:
        return None
    start = np.where(fg)[1].max() - len(fg) // 2
    length = x.max() - len(fg) // 2 - start + 1
    if start <= 0 or length < 8:
        return None
    return cut, size, count, float(start), float(length)


def views(im, model):
    cut, size, count, start, length = model
    labels, stats, centers = components(im, cut)
    ids = np.flatnonzero(stats[:, 4] > 0.3 * size)
    if len(ids) != count or not np.all(
        (stats[ids, 4] > 0.76 * size) & (stats[ids, 4] < 1.4 * size)
    ):
        return [], []
    gray = cv.cvtColor(im, cv.COLOR_BGR2GRAY)
    patches = []
    poses = []
    for i in ids:
        l, t, w, h, _ = stats[i]
        u, v = np.where(labels[t : t + h, l : l + w] == i + 1)
        _, axes = np.linalg.eigh(np.cov(v, u))
        for sign in (-1, 1):
            a, b = axes[:, -1] * sign
            cx, cy = centers[i]
            scale = length / 32
            origin = start - 8 * scale
            mat = np.array(
                [
                    [a * scale, -b * scale, cx + a * origin + b * 24 * scale],
                    [b * scale, a * scale, cy + b * origin - a * 24 * scale],
                ]
            )
            patches.append(
                cv.warpAffine(
                    gray, mat, (SIDE, SIDE), flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP
                )
            )
            poses.append(mat)
    return patches, poses


def examples(train, model):
    normal = []
    for im in train:
        normal.extend(views(im, model)[0])
    x = np.array(normal, dtype="f")
    strength = np.median(x[:, 23:26, 11:34], (1, 2))
    ends = x[strength > np.percentile(strength, 60)]
    if not len(ends):
        raise ValueError("No contrast among ends")
    return x, ends


def simulate(patch, rng, shorten=False):
    # Warp the observed extension away from its normal axis after a random joint.
    y, x = np.indices(patch.shape, dtype="f")
    pivot = rng.uniform(8, 28)
    if shorten:
        erase = (x >= pivot) & (abs(y - 24) < 5)
        broken = patch.copy()
        broken[erase] = np.roll(patch, 10, axis=0)[erase]
        return broken, ((x >= pivot) & (x < 40) & (abs(y - 24) < 2)).astype("f")
    angle = rng.choice([-1, 1]) * rng.uniform(0.32, 1.3)
    t = np.clip((x - pivot) / 8, 0, 1)
    warp = angle * t
    u = pivot + (x - pivot) * np.cos(warp) + (y - 24) * np.sin(warp)
    v = 24 - (x - pivot) * np.sin(warp) + (y - 24) * np.cos(warp)
    im = cv.remap(
        patch,
        u.astype("f"),
        v.astype("f"),
        cv.INTER_LINEAR,
        borderMode=cv.BORDER_REFLECT_101,
    )
    moved = (abs(v - 24) < 1.9) & (u > pivot - 2) & (u < 40)
    expected = (abs(y - 24) < 2) & (x > pivot - 2) & (x < 40)
    return im, (moved | expected).astype("f")


def features(x):
    v = torch.from_numpy(np.stack(x)).float()[:, None] / 128
    ridge = v - nn.functional.avg_pool2d(v, 7, 1, 3)
    y, x = torch.meshgrid(
        torch.linspace(-1, 1, SIDE), torch.linspace(-1, 1, SIDE), indexing="ij"
    )
    return torch.cat([v, ridge, x.expand_as(v), y.expand_as(v)], 1)


def fit(sets, seed, steps=500, shorten=True, *, fine=False):
    normal, ends = sets
    rng = np.random.default_rng(seed)
    fake, target = zip(
        *(
            simulate(ends[i], rng, shorten and j % 4 == 0)
            for j, i in enumerate(rng.integers(len(ends), size=2000))
        ),
        strict=True,
    )
    pos = features(fake)
    neg = features(normal)
    masks = torch.from_numpy(np.stack(target))
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        if fine:
            from .site_arc import Arc, overlap

            net = Arc()
        else:
            net = nn.Sequential(
                nn.Conv2d(4, 12, 5, 2, 2),
                nn.SiLU(),
                nn.Conv2d(12, 16, 3, 2, 1),
                nn.SiLU(),
                nn.Conv2d(16, 24, 3, 1, 1),
                nn.SiLU(),
                nn.Conv2d(24, 16, 3, 1, 1),
                nn.SiLU(),
                nn.Conv2d(16, 2, 1),
            )
        opt = torch.optim.AdamW(net.parameters(), lr=0.004)
        for _ in range(steps):
            i = torch.randint(len(pos), (24,))
            j = torch.randint(len(neg), (48,))
            z = net(torch.cat([pos[i], neg[j]]))
            m = nn.functional.avg_pool2d(masks[i, None], 2 if fine else 4)[:, 0]
            target = torch.cat([m, torch.zeros_like(z[24:, 0])])
            loss = nn.functional.binary_cross_entropy_with_logits(
                z[:, 0], target, pos_weight=torch.tensor(5.0)
            ) + nn.functional.binary_cross_entropy_with_logits(
                z[:, 1].mean((1, 2)), (torch.arange(len(z)) < len(i)).float()
            )
            if fine:
                loss = loss + overlap(z[: len(i), 0], m)
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net.eval()


@torch.no_grad()
def proposals(im, model, nets):
    patches, poses = views(im, model)
    if not patches:
        return {}
    x = features(patches)
    out = {}
    for s, net in nets.items():
        pred = net(x)
        fields = pred[:, 0]
        scores = pred[:, 1].mean((1, 2))
        j = int(scores.argmax())
        grid = cv.resize(fields[j].sigmoid().numpy(), (SIDE, SIDE))
        out[s] = (float(scores[j]), cv.warpAffine(grid, poses[j], im.shape[:2][::-1]))
    return out


def inspect(train, val, photos, prior, seed, shorten=True):
    from .site_route import discover_route

    mode, pop, _ = discover_route(train, val)
    model = geometry(train, pop.count) if mode == "stationary" else None
    if model is None:
        yield from prior
        return
    sets = examples(train, model)
    nets = {str(seed): fit(sets, seed, shorten=shorten)}
    limits = {}
    for im in val:
        for s, (score, _) in proposals(im, model, nets).items():
            limits[s] = max(limits.get(s, -float("inf")), score)
    for im, old in zip(photos, prior, strict=True):
        opts = proposals(im, model, nets)
        if all(s in opts and s in limits and opts[s][0] > limits[s] for s in nets):
            yield opts[str(seed)][1] > 0.5
        else:
            yield old
