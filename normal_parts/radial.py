"""Gradient voting and self-supervised typing of recurrent round parts."""

import cv2 as cv
import numpy as np
import torch
from scipy.spatial import cKDTree
from torch import nn

RADII = np.linspace(0.3, 1.14, 20)


def votes(gray, radius, area):
    smooth = cv.GaussianBlur(gray, (5, 5), 1)
    dx = cv.Sobel(smooth, cv.CV_32F, 1, 0)
    dy = cv.Sobel(smooth, cv.CV_32F, 0, 1)
    mag = cv.magnitude(dx, dy)
    y, x = np.where((mag > 95) & (area > 0))
    unit = np.stack([dx[y, x], dy[y, x]]) / mag[y, x]
    acc = np.zeros_like(gray, "f")
    for fraction in (1, 0.91, -0.68, -0.55):
        xx, yy = np.rint([x, y] + fraction * radius * unit).astype(int)
        valid = (xx >= 0) & (xx < gray.shape[1]) & (yy >= 0) & (yy < gray.shape[0])
        np.add.at(acc, (yy[valid], xx[valid]), 1)
    acc = cv.GaussianBlur(acc, (11, 11), radius * 0.1) * area
    results = []
    for _ in range(10):
        _, v, _, (x, y) = cv.minMaxLoc(acc)
        cv.circle(acc, (x, y), round(1.4 * radius), 0, -1)
        results.append((v, x, y))
    return np.array(results)


def profiles(im, peaks, r):
    angle = np.linspace(0, 2 * np.pi, 80, endpoint=False)
    radii = RADII * r
    grid = np.stack([np.outer(radii, f(angle)) for f in (np.cos, np.sin)], axis=-1)
    xy = peaks[:, None, None, 1:] + grid
    colors = (
        cv.remap(im, xy.astype("f").reshape(-1, len(angle), 2), None, cv.INTER_LINEAR)
        .reshape(len(peaks), len(radii), -1, 3)
        .astype("f")
    )
    gray = colors.mean(-1)
    mean = gray.mean((1, 2), keepdims=True)
    norm = (gray - mean) / (gray.std((1, 2), keepdims=True) + 2)
    features = np.concatenate(
        [
            norm.mean(2),
            norm.std(2),
            np.percentile(norm, 25, axis=2),
            np.percentile(norm, 75, axis=2),
        ],
        1,
    )
    # Check angular continuity separately from mean appearance. A broken
    # edge can look like a different part when averaged over orientation.
    b, g, red = colors.transpose(3, 0, 1, 2)
    stain = (g - np.maximum(red, b) > 10).mean((1, 2))
    broken = (gray[:, 7:17].max(1) < 110).mean(1)
    center = gray[:, :4].mean((1, 2))
    return features.astype("f"), np.stack([stain, broken, center], 1)


class TypeNet(nn.Sequential):
    @classmethod
    def learn(cls, features, labels, expected, seed):
        torch.manual_seed(seed)
        x = torch.tensor(features)
        target = torch.tensor(labels, dtype=torch.long)
        counts = torch.tensor(expected, dtype=torch.float32)
        net = cls(nn.Linear(x.shape[-1], 32), nn.SiLU(), nn.Linear(32, len(expected)))
        opt = torch.optim.AdamW(net.parameters(), lr=0.009)
        for _ in range(350):
            logits = net(x + torch.randn_like(x) * 0.04)
            pred = logits.softmax(-1).sum(1)
            loss = (
                nn.functional.cross_entropy(logits.transpose(1, 2), target)
                + (pred - counts).square().mean() * 2
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
        return net.eval()


class RadialSupport:
    """Estimate class-specific boundaries and a normal embedding neighborhood."""

    @torch.no_grad()
    def __init__(self, net, features, radius):
        self.encoder = net[:2]
        x = torch.from_numpy(features).flatten(0, 1)
        kinds = net(x).argmax(-1).numpy()
        vectors = self.encoder(x).numpy()
        self.regions = {}
        for k in np.unique(kinds):
            group = kinds == k
            profile = x.numpy()[group, : len(RADII)].mean(0)
            # The first feature block measures brightness relative to the
            # same object's mean. Infer both radial boundaries from it.
            support = radius * RADII[profile > 0]
            if len(support) < 2 or group.sum() < 4:
                continue
            tree = cKDTree(vectors[group])
            # Leave each training object out of its own neighbor search.
            distance = tree.query(vectors[group], k=4)[0][:, -1]
            self.regions[k] = (
                tree,
                distance.max(),
                round(support.min()),
                round(support.max()),
            )

    @torch.no_grad()
    def unfamiliar(self, image, candidate, radius):
        """Check all normal classes even if classification is ambiguous."""
        if not self.regions:
            return False
        features, _ = profiles(image, candidate[None], radius)
        vector = self.encoder(torch.from_numpy(features)).numpy()
        return all(
            tree.query(vector, k=3)[0][0, -1] > limit
            for tree, limit, _, _ in self.regions.values()
        )

    @torch.no_grad()
    def excess(self, image, disks, radius, kinds, expected, score):
        counts = np.bincount(kinds, minlength=len(expected))
        extra = np.flatnonzero(counts > expected)
        if not len(extra):
            return False
        features, _ = profiles(image, disks, radius)
        vectors = self.encoder(torch.from_numpy(features)).numpy()
        for k in extra:
            if k not in self.regions:
                return False
            tree, limit, _, _ = self.regions[k]
            if tree.query(vectors[kinds == k], k=3)[0][:, -1].max() > limit:
                return False
        for k in extra:
            _, _, inside, outside = self.regions[k]
            for _, x, y in disks[kinds == k]:
                center = (int(x), int(y))
                cv.circle(score, center, outside, 0.88, -1)
                cv.circle(score, center, inside, 0, -1)
        return True


def oversized(gray, r, area):
    smooth = cv.GaussianBlur(gray, (5, 5), 1)
    dx = cv.Sobel(smooth, cv.CV_32F, 1, 0)
    dy = cv.Sobel(smooth, cv.CV_32F, 0, 1)
    mag = cv.magnitude(dx, dy)
    y, x = np.where((mag > 65) & (area > 0))
    unit = np.stack([dx[y, x], dy[y, x]]) / mag[y, x]
    acc = np.zeros_like(gray, "f")
    a = []
    for rad in np.arange(1.38 * r, r * 3.1, 3):
        xx, yy = np.rint([x, y] + rad * unit).astype(int)
        valid = (xx >= 0) & (xx < gray.shape[1]) & (yy >= 0) & (yy < gray.shape[0])
        acc.fill(0)
        np.add.at(acc, (yy[valid], xx[valid]), 1)
        heat = cv.GaussianBlur(acc, (15, 15), 3) * area
        _, v, _, (u, w) = cv.minMaxLoc(heat)
        theta = np.arange(128) * 2 * np.pi / 128
        radii = np.arange(1, rad + 9)
        px = np.float32(u + np.outer(radii, np.cos(theta)))
        py = np.float32(w + np.outer(radii, np.sin(theta)))
        z = cv.remap(smooth, px, py, cv.INTER_LINEAR).astype("f")
        grad = z[:-4] - z[4:]
        up = (grad < -22).mean(1)
        down = (grad > 22).mean(1)
        k = round(rad) - 3
        outer = down[k - 4 : k + 5].max()
        inner = up[: k - 5].max()
        # The voting grid is coarse. Refine the contour from the strongest
        # median outward intensity drop after finding the center.
        edge = np.median(grad, axis=1)
        radius = k - 4 + edge[k - 4 : k + 6].argmax() + 3
        a.append([v, u, w, radius, outer, inner, up[: k - 5].argmax() + 3])
    return max(a, key=lambda c: c[4] * c[5])


def inner_boundary(gray, disks, r, area):
    """Vote for a novel aperture, including objects with low outer contrast."""
    smooth = cv.GaussianBlur(gray, (5, 5), 1)
    dx = cv.Sobel(smooth, cv.CV_32F, 1, 0)
    dy = cv.Sobel(smooth, cv.CV_32F, 0, 1)
    mag = cv.magnitude(dx, dy)
    y, x = np.where(mag > 55)
    unit = np.stack([dx[y, x], dy[y, x]]) / mag[y, x]
    acc = np.zeros_like(gray, "f")
    for radius in range(round(r * 0.86), round(r * 1.4), 2):
        xx, yy = np.rint([x, y] - radius * unit).astype(int)
        valid = (xx >= 0) & (xx < gray.shape[1]) & (yy >= 0) & (yy < gray.shape[0])
        np.add.at(acc, (yy[valid], xx[valid]), 1)
    acc = cv.GaussianBlur(acc, (15, 15), 2.6) * area
    for _, x, y in disks:
        cv.circle(acc, (int(x), int(y)), round(r * 1.36), 0, -1)
    _, v, _, (x, y) = cv.minMaxLoc(acc)
    theta = np.arange(128) * 2 * np.pi / 128
    radii = np.arange(1, round(3.7 * r))
    px = np.float32(x + np.outer(radii, np.cos(theta)))
    py = np.float32(y + np.outer(radii, np.sin(theta)))
    z = cv.remap(smooth, px, py, cv.INTER_LINEAR).astype("f")
    grad = z[:-4] - z[4:]
    split = round(1.45 * r)
    up = (grad < -22).mean(1)
    down = (grad > 12).mean(1)
    start = round(0.68 * r)
    inner = up[start:split].argmax() + start
    outer = down[split:].argmax() + split
    strength = v * up[inner] * down[outer] * np.sqrt((outer + 3) / r)
    return strength, (x, y), int(inner + 3), int(outer + 3)


def damaged_sector(im, x, y, r):
    theta = np.linspace(0, 2 * np.pi, 80, endpoint=False)
    radii = np.linspace(r * 0.52, r * 1.07, 15)
    px = np.float32(x + np.outer(radii, np.cos(theta)))
    py = np.float32(y + np.outer(radii, np.sin(theta)))
    z = cv.remap(im, px, py, cv.INTER_LINEAR).astype("f")
    smoothed = sum(np.roll(z, k, axis=1) for k in (-1, 0, 1)) / 3
    peak = smoothed.max(0)
    gap = peak < 115
    active = sum(np.roll(gap, k).astype(int) for k in range(-4, 5)) >= 3
    if (z[1:12].std(0) < 4).sum() < 5:
        return np.zeros_like(im, bool)
    if active.sum() < 8:
        return np.zeros_like(im, bool)
    iy, ix = np.ogrid[: im.shape[0], : im.shape[1]]
    radius = np.hypot(ix - x, iy - y)
    phase = np.rint(np.arctan2(iy - y, ix - x) * len(theta) / (2 * np.pi)).astype(int)
    return active[phase] & (radius > r * 0.54) & (radius < r * 1.15)


def small_annulus(im, disks, r, interior):
    """Compare concentric bands, discounting the high variance of normal highlights."""
    width = round(0.8 * r)
    y, x = np.ogrid[-width : width + 1, -width : width + 1]
    d = np.hypot(y, x) / r
    img = im.astype("f")

    def mean(a, mask):
        return cv.filter2D(a, -1, np.float32(mask / mask.sum()))

    band = (d >= 0.4) & (d <= 0.65)
    peak = mean(img, band)
    variance = np.maximum(0, mean(img * img, band) - peak**2)
    base = np.maximum(mean(img, d <= 0.29), mean(img, (d >= 0.77) & (d <= 0.91)))
    score = (peak - base) / (np.sqrt(variance) + 10) * interior
    for _, x, y in disks:
        cv.circle(score, (int(x), int(y)), round(1.2 * r), 0, -1)
    _, value, _, center = cv.minMaxLoc(score)
    return value, center


def outer_contour(im, center, radius, hole):
    """Fit a convex rim when angular edges deviate from a circle."""
    theta = np.arange(128) * 2 * np.pi / 128
    unit = np.stack([np.cos(theta), np.sin(theta)], -1)
    radii = np.arange(radius - 7, radius + 10)
    xy = center + radii[:, None, None] * unit
    smooth = cv.GaussianBlur(im, (5, 5), 1)
    z = cv.remap(smooth, xy.astype("f"), None, cv.INTER_LINEAR).astype("f")
    grad = z[:-4] - z[4:]
    edges = np.where(grad.max(0) > 30, radii[grad.argmax(0)] + 2, radius)
    mask = np.zeros_like(im)
    if np.percentile(edges, 95) - np.percentile(edges, 5) >= 5:
        points = np.rint(center + edges[:, None] * unit).astype(np.int32)
        cv.fillConvexPoly(mask, cv.convexHull(points), 1)
    else:
        cv.circle(mask, center, radius, 1, -1)
    cv.circle(mask, center, hole, 0, -1)
    return mask > 0
