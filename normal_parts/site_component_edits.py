"""Learn pixel masks for local edits to recurring compact components."""

import cv2 as cv
import numpy as np
import torch


def crops(image, points, radius):
    """Sample at the scale of the learned template, retaining the spare candidate."""
    centers = (points[:, :2] + 0.5) * image.shape[1::-1] / [256, 192] - 0.5
    scale = radius * image.shape[1] / (256 * 25)
    y, x = np.mgrid[-26:27, -26:27]
    grid = centers[:, None, None, :] + np.stack([x, y], 2) * scale
    raw = cv.remap(image, grid.astype("f").reshape(-1, 53, 2), None, cv.INTER_LINEAR)
    return raw.reshape(len(points), 53, 53, 3)


def shrink(raw):
    return np.stack([cv.resize(p, (27, 27), interpolation=cv.INTER_AREA) for p in raw])


def geometry(samples):
    """Measure the bright band around the dark center on normal patches."""
    y, x = np.mgrid[-13:14, -13:14]
    bins = np.rint(np.hypot(x, y))
    profile = np.array([np.median(samples[:, bins == i]) for i in range(14)])
    base = profile[:3].mean()
    band = np.flatnonzero(profile > (base + profile.max()) / 2)
    if len(band) < 2 or band[0] < 3 or band[-1] >= 13 or profile.max() - base < 30:
        return None
    return round(0.75 * band[0]), int(band[-1])


def examples(samples, seed, band):
    """Simulate lost material, an obstruction and a change of surface color."""
    inner, outer = band
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[-13:14, -13:14]
    r = np.hypot(x, y)
    result = []
    for i, patch in enumerate(samples[rng.permutation(len(samples))]):
        im = patch.astype("f")
        t = rng.uniform(-np.pi, np.pi)
        d = x * np.cos(t) + y * np.sin(t)
        a = y * np.cos(t) - x * np.sin(t)
        kind = i % 4
        mask = np.zeros(r.shape, bool)
        if kind == 1:
            mask = (d > inner - 1) & (r < outer + 1) & (abs(a) < rng.uniform(3, 6))
            im[mask] = np.median(im[r < 4], 0)
        if kind == 2:
            mask = (abs(d + rng.uniform(-3, 3)) < rng.uniform(1, 5)) & (r < inner)
            im[mask] = rng.uniform(120, 225) + rng.normal(0, 10, (mask.sum(), 1))
        if kind == 3:
            mask = (r > inner) & (r < outer)
            im[mask] = im[mask, ::-1] + rng.normal(0, 25, (mask.sum(), 1))
        result.append(np.dstack([im, *[mask & (kind == j) for j in (1, 2, 3)]]))
    return np.stack(result)


def encode(p):
    z = torch.tensor(p.astype("f")).permute(0, 3, 1, 2)
    y, x = torch.meshgrid(torch.arange(-13, 14), torch.arange(-13, 14), indexing="ij")
    return torch.stack(
        [
            z.mean(1) / 100 - 1,
            (z[:, 0] - z[:, 2]) / 40,
            torch.sqrt(x * x + y * y).expand(len(z), -1, -1) / 10,
        ],
        1,
    )


@torch.random.fork_rng(devices=[])
def fit(samples, seed, band, steps=450):
    from torch import nn

    torch.manual_seed(seed)
    data = examples(samples, seed, band)
    x = encode(data[:, :, :, :3])
    y = torch.tensor(data[:, :, :, 3:]).float().permute(0, 3, 1, 2)
    net = nn.Sequential(
        nn.Conv2d(3, 12, 3, padding=1),
        nn.SiLU(),
        nn.Conv2d(12, 12, 3, padding=1),
        nn.SiLU(),
        nn.Conv2d(12, 12, 3, dilation=2, padding=2),
        nn.SiLU(),
        nn.Conv2d(12, 3, 3, padding=1),
    )
    opt = torch.optim.Adam(net.parameters(), lr=0.004)
    for _ in range(steps):
        ids = torch.randint(len(x), (24,))
        logits = net(x[ids])
        loss = nn.functional.binary_cross_entropy_with_logits(
            logits, y[ids], pos_weight=torch.tensor(5.0)
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


@torch.no_grad()
def predict(net, samples):
    return torch.cat([net(x).sigmoid() for x in encode(samples).split(64)]).numpy()


def evidence(raw, band):
    """Measure rim continuity, center variation and color on the full crop."""
    inner, outer = band
    gray = raw.mean(3).astype("f")
    a = np.arange(72) * np.pi / 36

    def rays(start, stop):
        x = 26 + np.cos(a[:, None]) * np.arange(start, stop)
        y = 26 + np.sin(a[:, None]) * np.arange(start, stop)
        return np.stack(
            [cv.remap(p, x.astype("f"), y.astype("f"), cv.INTER_LINEAR) for p in gray]
        )

    def weakest(values, half):
        return np.mean([np.roll(values, k, 1) for k in range(-half, half + 1)], 0).min(
            1
        )

    peak = rays(2 * inner, 2 * outer + 2).max(2)
    light = rays(2 * inner + 3, 2 * outer - 1).mean(2)
    y, x = np.mgrid[-26:27, -26:27]
    distance = np.hypot(x, y)
    color = raw[:, :, :, 2].astype("f") - raw[:, :, :, 0]
    return np.stack(
        [
            weakest(peak, 4),
            weakest(light, 2) / np.maximum(np.median(light, 1), 1),
            gray[:, distance < 1.5 * inner].std(1),
            color[:, (distance >= 2 * inner + 3) & (distance <= 2 * outer - 1)].mean(1),
        ],
        1,
    )


def project(prob, point, shape, radius):
    center = np.rint((point[:2] + 0.5) * shape[::-1] / [256, 192] - 0.5).astype(int)
    half = round(26 * radius * shape[1] / (256 * 25))
    size = 2 * half + 1
    mask = cv.resize(prob, (size, size)) > 0.5
    x, y = center
    result = np.zeros((shape[0] + 2 * half, shape[1] + 2 * half), bool)
    result[y : y + size, x : x + size] = mask
    return result[half:-half, half:-half]


def train_review(images, points, radius, seed):
    train, val, test = images

    def collect(ims, pts):
        return np.concatenate(
            [crops(im, p[:-1], radius) for im, p in zip(ims, pts, strict=True)]
        )

    raw = collect(train, points[0])
    samples = shrink(raw)
    band = geometry(samples)
    if band is None or band[1] - band[0] < 3 or not len(val):
        return None
    contrast, color = evidence(raw, band)[:, 2:].max(0)
    peak, dip = evidence(collect(val, points[1]), band)[:, :2].min(0)
    spare = points[0][:, -1, 2].max()
    model = fit(samples, seed, band)

    def review(i, mask):
        pts = points[2][i]
        raw = crops(test[i], pts, radius)
        unit = (radius * mask.shape[1] / 256) ** 2
        area = mask.sum() / unit
        broad = 5 < area < 25
        for k, (strength, ratio, variation, tint) in enumerate(evidence(raw, band)):
            if pts[k, 2] <= spare:
                continue
            if pts[-1, 2] > spare:
                # Preserve inventory alarms unless the extra item has unusual material.
                if not (broad and k == len(pts) - 1 and tint > color):
                    continue
                kind = 2
            elif strength < 0.7 * peak or (broad and ratio < dip):
                kind = 0
            elif broad and variation > contrast:
                kind = 1
            else:
                continue
            prob = predict(model, shrink(raw[k : k + 1]))[0, kind]
            if prob.sum() < 0.1 * np.pi * (band[1] - 1) ** 2:
                continue
            out = project(prob, pts[k], mask.shape, radius)
            if out.any():
                return out
        return mask

    return review
