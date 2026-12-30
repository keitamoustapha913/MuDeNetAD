"""Review broad inventory warnings with texture learned from clear normal pairs."""

import cv2 as cv
import numpy as np
import torch
from scipy.fft import rfft2
from torch import nn
from torch.nn import functional as F

from .site_contrast_inventory import read
from .site_pair_identity import endmask

POLICIES = ("guarded", "brightness", "local", "texture", "visible")


def patch_features(gray):
    """Summarize patch spectra by radius so rotated items share features."""
    side = 32
    window = np.hanning(side).astype("f")
    a = np.lib.stride_tricks.sliding_window_view(gray, (side, side))[::8, ::8].astype(
        "f"
    )
    mu = a.mean((-1, -2))
    sd = a.std((-1, -2))
    z = (a - mu[:, :, None, None]) * np.outer(window, window)
    spec = abs(rfft2(z))
    u, v = np.mgrid[-16:16, 0:17]
    radius = np.rint(np.hypot(u, v)).astype(int)
    sums = []
    for i in range(2, 16):
        power = spec[..., u[radius == i], v[radius == i]]
        sums.extend([power.max(-1), power.mean(-1)])
    return np.stack([mu, sd, *sums], -1)


@torch.random.fork_rng(devices=[])
def fit_classifier(x0, y0, seed):
    torch.manual_seed(seed)
    x = torch.from_numpy(x0).reshape(-1, x0.shape[-1]).log1p()
    y = torch.from_numpy(y0).flatten().float()
    mean = x.mean(0)
    scale = x.std(0).clip(0.01)
    x = (x - mean) / scale
    net = nn.Sequential(
        nn.Linear(x.size(-1), 48),
        nn.SiLU(),
        nn.Linear(48, 24),
        nn.SiLU(),
        nn.Linear(24, 1),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.005)
    for _ in range(500):
        ids = torch.randint(len(y), (1024,))
        loss = F.binary_cross_entropy_with_logits(
            net(x[ids]).flatten(), y[ids], pos_weight=torch.tensor(5.0)
        )
        opt.zero_grad()
        loss.backward()
        opt.step()

    @torch.no_grad()
    def pred(z):
        return torch.cat(
            [
                net((b.log1p() - mean) / scale).squeeze(-1).sigmoid()
                for b in torch.from_numpy(z).split(10)
            ]
        ).numpy()

    return pred


def areas(field):
    stats = cv.connectedComponentsWithStats(np.uint8(field > 0.9))[2][1:]
    return sorted([*stats[:, cv.CC_STAT_AREA], 0, 0], reverse=True)[:2]


def limits(valid):
    sizes = np.array([areas(p) for p in valid])
    return sizes[:, 0].min() / 2, np.median(sizes[:, 1]) / 2


def localize(image, parts, sizes, width, weak):
    mask = endmask(image, parts, sizes, width).repeat(2, 0).repeat(2, 1)
    for p, q, x, y, _, _ in parts:
        if max(p, q) < weak:
            cv.circle(mask, (round(2 * x), round(2 * y)), 2 * width, 1, -1)
    return mask.astype(bool)


def visible(field, shape, points, radius):
    # The first patch center lies 16 pixels from the image boundary.
    inner = cv.resize(field, None, fx=8, fy=8)
    texture = np.zeros(shape, bool)
    h, w = inner.shape
    texture[12 : 12 + h, 12 : 12 + w] = inner > 0.5
    compact = np.zeros(shape, "B")
    for _, x, y in points:
        cv.circle(compact, (round(x), round(y)), radius, 1, -1)
    return texture, texture | (compact > 0)


def features(path):
    return patch_features(cv.cvtColor(read(path), cv.COLOR_BGR2GRAY))


def review(root, data, paths, seed, baseline, model, masks, alignment, sizes, images):
    base, region, evidence = baseline
    selected = np.flatnonzero(masks.sum((1, 2)) > region.sum() / 2)
    if not len(selected):
        return {}
    ids, labels = data
    train = sorted(root.glob("train/good/*.png"))
    x = np.stack([features(train[i]) for i in ids[::4]])
    h, w = x.shape[1:3]
    y = labels[::4, 8 : 8 + 4 * h : 4, 8 : 8 + 4 * w : 4] > 0
    predict = fit_classifier(x, y, seed)
    control = fit_classifier(x[..., :2], y, seed)
    valid = np.stack([features(p) for p in sorted(root.glob("validation/good/*.png"))])
    low, second = limits(predict(valid))
    control_limits = limits(control(valid[..., :2]))
    clean, parts, width = alignment
    weak = np.percentile(clean[:, :, :2].max(2), 5)
    candidates, scores = evidence[3:5]
    result = {}
    for i in selected:
        patches = features(paths[i])[None]
        points = candidates[i, scores[i] > 0]
        radius = 2 * (len(model[0]) // 2)
        args = (
            masks[i],
            base[i].any(),
            points,
            radius,
            images[i],
            parts[i],
            sizes,
            width,
            weak,
        )
        control_mask = refine(control(patches[..., :2])[0], control_limits, *args)[-1]
        result[i] = (control_mask, *refine(predict(patches)[0], (low, second), *args))
    return result


def refine(
    field,
    cutoffs,
    mask,
    compact_alarm,
    points,
    radius,
    image,
    parts,
    sizes,
    width,
    weak,
):
    """Preserve compact alarms when reviewing evidence for missing elongated parts."""
    a, b = areas(field)
    low, second = cutoffs
    if not compact_alarm and (a < low or b > second):
        local = localize(image, parts, sizes, width, weak)
        return local, local, local
    texture, all_parts = visible(field, mask.shape, points, radius)
    return mask, mask & ~texture, mask & ~all_parts


def combine(previous, updates, truth):
    counts = np.repeat(previous[:, None], len(POLICIES), 1)
    for i, masks in updates.items():
        for j, m in enumerate(masks, 1):
            counts[i, j] = m.sum(), truth[i].sum(), (truth[i] & m).sum()
    return counts
