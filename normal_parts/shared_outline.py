"""Learn mask refinement by corrupting foreground regions in normal images."""

import cv2 as cv
import numpy as np
import torch
from torch import nn


def crop(im, mask):
    x, y, w, h = cv.boundingRect(mask.astype("B"))
    side = max(w, h) * 2
    u, v = x + w // 2 - side // 2, y + h // 2 - side // 2
    if not side or min(u, v) < 0 or v + side > im.shape[0] or u + side > im.shape[1]:
        return None
    box = np.s_[v : v + side, u : u + side]
    return (
        box,
        cv.resize(im[box], (64, 64), interpolation=cv.INTER_AREA),
        cv.resize(mask[box].astype("B"), (64, 64), interpolation=cv.INTER_NEAREST),
    )


def samples(train):
    for image in train:
        im = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
        _, fg = cv.threshold(cv.GaussianBlur(im, (5, 5), 1), 0, 1, cv.THRESH_OTSU)
        fg = cv.morphologyEx(fg, cv.MORPH_CLOSE, np.ones((5, 5), "B"))
        for c in cv.findContours(fg, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[0]:
            area = cv.contourArea(c)
            if (
                area < im.size * 0.002
                or area > im.size * 0.05
                or area < cv.contourArea(cv.convexHull(c)) * 0.65
            ):
                continue
            mask = cv.drawContours(np.zeros_like(im), [c], 0, 1, -1)
            item = crop(im, mask)
            if item is not None:
                yield item[1:]


def features(im):
    x = im.astype("f")
    z = (x - np.median(x)) / max(x.std(), 5)
    return np.stack([z, (x - cv.blur(x, (7, 7))) / max(x.std(), 5)])


def corrupt(m, rng):
    size = int(rng.integers(1, 6))
    k = cv.getStructuringElement(cv.MORPH_ELLIPSE, (size * 2 + 1,) * 2)
    a = (cv.dilate if rng.random() < 0.6 else cv.erode)(m, k)
    if a.sum() < m.sum() * 0.3:
        a = m.copy()
    if rng.random() < 0.5:
        dim = int(rng.integers(2))
        p = np.quantile(np.where(a)[dim], rng.uniform(0.35, 0.9))
        a[np.indices(a.shape)[dim] > p] = 0
    return np.roll(a, rng.integers(-3, 4, 2), axis=(0, 1))


def shifted(im, m, rng):
    a = corrupt(m, rng)
    x, y, w, h = cv.boundingRect(a)
    cx, cy = x + w * 0.5, y + h * 0.5
    scale = 32 / max(w, h)
    M = np.float32([[scale, 0, 32 - cx * scale], [0, scale, 32 - cy * scale]])
    view = cv.warpAffine(im, M, (64, 64), borderMode=cv.BORDER_REPLICATE)
    noisy, target = [
        cv.warpAffine(k, M, (64, 64), flags=cv.INTER_NEAREST) for k in (a, m)
    ]
    return np.concatenate([features(view), noisy[None], target[None]])


@torch.random.fork_rng(devices=[])
def fit(bank, seed, steps=400, *, recrop=False):
    if not bank:
        raise ValueError("No training regions")
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = nn.Sequential(
        nn.Conv2d(3, 12, 3, padding=1),
        nn.SiLU(),
        nn.Conv2d(12, 12, 3, padding=2, dilation=2),
        nn.SiLU(),
        nn.Conv2d(12, 12, 3, padding=4, dilation=4),
        nn.SiLU(),
        nn.Conv2d(12, 12, 3, padding=2, dilation=2),
        nn.SiLU(),
        nn.Conv2d(12, 1, 3, padding=1),
    )
    optim = torch.optim.AdamW(net.parameters(), lr=0.004)
    if not recrop:
        bank = [(features(im), m) for im, m in bank]
    for _ in range(steps):
        batch = []
        for i in rng.integers(len(bank), size=10):
            x, m = bank[i]
            if recrop:
                item = shifted(x, m, rng)
            else:
                a = corrupt(m, rng)
                item = np.concatenate([x, a[None], m[None]])
            batch.append(np.rot90(item, int(rng.integers(4)), axes=(1, 2)))
        t = torch.from_numpy(np.stack(batch))
        loss = nn.functional.binary_cross_entropy_with_logits(
            net(t[:, :3])[:, 0], t[:, 3]
        )
        optim.zero_grad()
        loss.backward()
        optim.step()
    return net.eval()


@torch.no_grad()
def refine(net, image, prior):
    item = crop(cv.cvtColor(image, cv.COLOR_BGR2GRAY), prior)
    if item is None:
        return prior
    box, im, m = item
    x = np.concatenate([features(im), m[None]])
    prob = net(torch.from_numpy(x[None]))[0, 0].sigmoid().numpy()
    out = np.zeros_like(prior)
    out[box] = cv.resize(prob, out[box].shape[::-1]) > 0.5
    return out


def validation(bank, net):
    """Measure recovery of artificially corrupted foreground on held-out normals."""
    rng = np.random.default_rng(2027)
    a = []
    for im, m in bank:
        noisy = corrupt(m, rng)
        x = np.concatenate([features(im), noisy[None]])
        with torch.no_grad():
            out = net(torch.from_numpy(x[None]))[0, 0].numpy() > 0
        a.append([2 * (m & t).sum() / (m.sum() + t.sum()) for t in (noisy, out)])
    if not a:
        raise ValueError("No validation regions")
    return len(a), np.mean(a, 0)


def threshold(image, prior):
    item = crop(cv.cvtColor(image, cv.COLOR_BGR2GRAY), prior)
    if item is None:
        return prior
    box, im, m = item
    _, fg = cv.threshold(cv.GaussianBlur(im, (3, 3), 1), 0, 1, cv.THRESH_OTSU)
    fg = cv.morphologyEx(fg, cv.MORPH_CLOSE, np.ones((3, 3), "B"))
    candidates = cv.findContours(fg, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[0]
    masks = [cv.drawContours(np.zeros_like(m), [c], 0, 1, -1) for c in candidates]
    if not masks:
        return prior
    best = max(masks, key=lambda a: (a & m).sum() / (a | m).sum())
    if not (best & m).any():
        return prior
    out = np.zeros_like(prior)
    out[box] = cv.resize(best, out[box].shape[::-1], interpolation=cv.INTER_NEAREST) > 0
    return out


def recentered(bank, net):
    rng = np.random.default_rng(2027)
    a = []
    for im, m in bank:
        noisy = corrupt(m, rng)
        frame = cv.copyMakeBorder(im, 32, 32, 32, 32, cv.BORDER_REPLICATE)
        prior = np.pad(noisy, (32, 32)).astype(bool)
        target = np.pad(m, (32, 32)).astype(bool)
        out = refine(net, cv.cvtColor(frame, cv.COLOR_GRAY2BGR), prior)
        a.append(
            [2 * (target & t).sum() / (target.sum() + t.sum()) for t in (prior, out)]
        )
    return np.mean(a, 0)


def multiscale(images):
    """Sample both bright and dark regions at several local contrast levels."""
    for image in images:
        im = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
        smooth = cv.GaussianBlur(im, (5, 5), 1)
        seen = np.zeros_like(im)
        for level in np.unique(np.percentile(smooth, [10, 25, 50, 75, 90])):
            for invert in (False, True):
                fg = (smooth < level if invert else smooth > level).astype("B")
                fg = cv.morphologyEx(fg, cv.MORPH_CLOSE, np.ones((5, 5), "B"))
                for c in cv.findContours(fg, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[
                    0
                ]:
                    area = cv.contourArea(c)
                    if (
                        area < im.size * 0.001
                        or area > im.size * 0.05
                        or area < cv.contourArea(cv.convexHull(c)) * 0.65
                    ):
                        continue
                    mask = cv.drawContours(np.zeros_like(im), [c], 0, 1, -1)
                    if (mask & seen).sum() > mask.sum() * 0.5:
                        continue
                    item = crop(255 - im if invert else im, mask)
                    if item is not None:
                        seen |= mask
                        yield item[1:]
