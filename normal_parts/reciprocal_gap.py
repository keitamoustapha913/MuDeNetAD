"""Learn local disruptions in the space between discovered parts."""

import cv2 as cv
import numpy as np
import torch
from torch import nn


def crop(raw, masks, axis):
    image = raw.swapaxes(0, 1) if axis else raw
    h, w = image.shape[:2]
    if not masks.any((1, 2)).all():
        return None
    cols = masks.shape[2]
    edges = (masks.any(1) * np.arange(1, cols + 1)).max(1)
    left, inset = np.rint(edges * w / (2 * cols)).astype(int)
    right = w - inset
    if right - left < 4 or h < 4:
        return None
    data = cv.resize(
        image[:, left:right], ((right - left) // 4, h // 4), interpolation=cv.INTER_AREA
    )
    return left, right, data.astype("f") / 255


def corrupt(clean):
    n, _, height, width = clean.shape
    y, x = torch.meshgrid(torch.arange(height), torch.arange(width), indexing="ij")
    u, v = torch.rand(2, n, 1, 1)
    h, w = 1 + torch.rand(2, n, 1, 1) * 10
    target = (((x - u * width) / w) ** 2 + ((y - v * height) / h) ** 2 < 1)[:, None]
    fill = torch.rand(n, 1, 1, 1) * 0.8 + 0.1
    fill = (
        fill
        + (torch.rand(n, 3, 1, 1) - 0.5) * 0.2
        + torch.randn_like(clean) * torch.rand(n, 1, 1, 1) * 0.22
    )
    alpha = 0.5 + 0.5 * torch.rand(n, 1, 1, 1)
    return clean + alpha * target * (fill - clean), target


def rearrange(clean, altered, target):
    """Replace half the synthetic fills with texture from the same crop."""
    texture = torch.rot90(clean, 1, [2, 3])
    use = (torch.rand(len(clean), 1, 1, 1) < 0.5) & target
    return torch.where(use, texture, altered)


def fit(images, seed, normalize, steps=400, mixed=False):
    """Fit on synthetic patches. Freeze batch statistics before calibration."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        layers = []
        for d in (1, 2, 3):
            layers.append(nn.Conv2d(3 if d == 1 else 12, 12, 3, dilation=d, padding=d))
            if normalize:
                layers.append(nn.BatchNorm2d(12))
            layers.append(nn.SiLU())
        net = nn.Sequential(*layers, nn.Conv2d(12, 1, 1))
        opt = torch.optim.AdamW(net.parameters(), lr=0.004)
        for _ in range(steps):
            batch = []
            for i in rng.integers(len(images), size=16):
                a = images[i]
                h, w = a.shape[:2]
                u = rng.integers(h - 31)
                v = rng.integers(w - 31)
                batch.append(a[u : u + 32, v : v + 32])
            clean = torch.tensor(np.array(batch)).permute(0, 3, 1, 2)
            altered, target = corrupt(clean)
            if mixed:
                altered = rearrange(clean, altered, target)
            loss = nn.functional.binary_cross_entropy_with_logits(
                net(altered), target.float(), pos_weight=torch.tensor(3.0)
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
        return net.eval()


@torch.no_grad()
def scores(net, image):
    logits = net(torch.from_numpy(image).permute(2, 0, 1)[None])[0, 0].numpy()
    return logits, cv.blur(logits, (5, 5))


def outline(logits, peaks, limit):
    """Retain positive components that contain a calibrated peak."""
    if peaks.max() <= limit:
        return None
    labels = cv.connectedComponents(np.uint8(logits > 0))[1]
    ids = np.unique(labels[peaks > limit])
    if not (ids > 0).any():
        return None
    return np.isin(labels, ids[ids > 0])


def calibrate(net, normal):
    """Separate the image alarm threshold from the extent of its mask."""
    samples = []
    limit = -np.inf
    for image in normal:
        logits, peaks = scores(net, image)
        limit = max(limit, peaks.max())
        samples.append(logits[::4, ::4].flatten())
    return limit, max(0.0, float(np.percentile(np.concatenate(samples), 99)))


def compare(train, val, test, masks, axis, baseline, seed):
    n, k = len(train), len(train) + len(val)
    normal = []
    for group, offset in ((train, 0), (val, n)):
        for i, raw in enumerate(group):
            part = crop(raw, masks[offset + i], axis)
            if part is None or min(part[2].shape[:2]) < 32:
                return {}
            normal.append(part[2])
    if n < 8 or k == n:
        return {}
    results = {}
    for name in ("plain", "normalized", "mixed"):
        net = fit(normal[:n], seed, name != "plain", mixed=name == "mixed")
        limit, floor = calibrate(net, normal)
        variants = {name: 0.0}
        if name == "mixed":
            variants["calibrated"] = floor
        for variant in variants:
            results[variant] = {}
        for i, raw in enumerate(test):
            if np.any(baseline[i]):
                continue
            part = crop(raw, masks[k + i], axis)
            if part is None:
                continue
            left, right, image = part
            logits, peaks = scores(net, image)
            for variant, threshold in variants.items():
                active = outline(logits - threshold, peaks, limit)
                if active is not None:
                    result = np.zeros(raw.shape[:2], bool)
                    view = result.T if axis else result
                    view[:, left:right] = (
                        cv.resize(active.astype("f"), (right - left, view.shape[0]))
                        > 0.5
                    )
                    results[variant][i] = result
    return results
