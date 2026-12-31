"""Recognize incomplete parts and predict erased pixels using only normal crops."""

import cv2 as cv
import numpy as np
import torch
from torch import nn

from moving_presence import suppress


def patches(images, points, radius):
    out = []
    for im, row in zip(images, points, strict=True):
        gray = cv.cvtColor(im, cv.COLOR_BGR2GRAY)
        out.append(
            [
                cv.resize(
                    cv.getRectSubPix(gray, (2 * radius + 1,) * 2, tuple(p)),
                    (24, 24),
                    interpolation=cv.INTER_AREA,
                )
                for p in row
            ]
        )
    return np.asarray(out)


def centered(x):
    return x - x.mean((1, 2), keepdim=True)


def fit(crops, seed, erase=True, steps=300):
    """Learn presence and a separate loss map from matching synthetic examples."""
    x = torch.tensor(crops, dtype=torch.float32) / 255
    k = x.shape[1] // 2
    pos = x[:, :k].reshape(-1, 24, 24)
    neg = x[:, k:].reshape(-1, 24, 24)
    y, u = torch.meshgrid(
        torch.linspace(-1, 1, 24), torch.linspace(-1, 1, 24), indexing="ij"
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = nn.Sequential(
            nn.Flatten(), nn.Linear(576, 48), nn.SiLU(), nn.Linear(48, 1)
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.003)
        with torch.random.fork_rng(devices=[]):
            decoder = nn.Sequential(
                nn.Flatten(), nn.Linear(576, 64), nn.SiLU(), nn.Linear(64, 576)
            )
        recon = torch.optim.AdamW(decoder.parameters(), lr=0.003)
        for _ in range(steps):
            a = pos[torch.randint(len(pos), (64,))]
            b = neg[torch.randint(len(neg), (64,))]
            angle = torch.rand(64, 1, 1) * 2 * np.pi
            mask = y * angle.cos() + u * angle.sin() > torch.rand(64, 1, 1) * 1.6 - 0.25
            fill = b.median(-1, keepdim=True).values.median(-2, keepdim=True).values
            partial = torch.where(mask, fill, a)
            z = torch.cat([partial if erase else a, b])
            pred = net(centered(z)).flatten()
            loss = nn.functional.softplus(torch.cat([-pred[:64], pred[64:]])).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            logits = decoder(centered(partial)).view_as(partial)
            error = nn.functional.binary_cross_entropy_with_logits(logits, mask.float())
            recon.zero_grad()
            error.backward()
            recon.step()

    @torch.no_grad()
    def apply(crops):
        z = centered(torch.tensor(crops, dtype=torch.float32).reshape(-1, 24, 24) / 255)
        return net(z).numpy().reshape(crops.shape[:2]), decoder(
            z
        ).sigmoid().numpy().reshape(crops.shape)

    return apply


def cutoff(scores, points, k, distance):
    ranked = np.sort(suppress(points, scores, distance), axis=1)[:, ::-1]
    lo = ranked[:, k].max()
    hi = ranked[:, k - 1].min()
    if not np.isfinite([lo, hi]).all() or lo >= hi:
        return None
    return float((lo + hi) / 2)


def restore(shape, center, r, prob):
    out = np.zeros(shape, bool)
    x, y = np.rint(center).astype(int)
    pixels = cv.resize(prob, (2 * r + 1,) * 2) > 0.5
    i, j = np.where(pixels)
    i, j = i + y - r, j + x - r
    keep = (i >= 0) & (i < shape[0]) & (j >= 0) & (j < shape[1])
    out[i[keep], j[keep]] = True
    return out


def review(base, xy, features, crops, region, r, network, threshold):
    scores, maps = network(crops)
    visible = suppress(xy, base.presence(features), base.distance) > base.cutoff
    original = base.predict(xy, features, region, r)
    for (reason, mask), points, keep, row, probs in zip(
        original, xy, visible, scores, maps, strict=True
    ):
        if (
            reason == "missing"
            and threshold is not None
            and keep.sum() == base.count - 1
        ):
            distances = np.linalg.norm(points[:, None] - points[keep][None], axis=-1)
            eligible = (distances.min(1) >= base.distance) & ~keep
            j = np.argmax(np.where(eligible, row, -np.inf))
            if eligible[j] and row[j] > threshold:
                yield "partial", restore(region.shape, points[j], r, probs[j])
                continue
        yield reason, mask


def reassess(base, xy, features, crops, region, r, network, valid_crops, valid_points):
    """Recount independently and require damage above normal decoder noise."""
    from set_localization import conflicts, project

    valid_scores, valid_maps = network(valid_crops)
    threshold = cutoff(valid_scores, valid_points, base.count, 0)
    if threshold is None:
        yield from base.predict(xy, features, region, r)
        return
    normal = valid_maps[valid_scores > threshold]
    limit = np.percentile((normal > 0.5).sum((1, 2)), 95)
    scores, maps = network(crops)
    original = base.predict(xy, features, region, r)
    for (reason, mask), points, x, row, probs in zip(
        original, xy, features, scores, maps, strict=True
    ):
        visible = row > threshold
        if reason != "missing" or visible.sum() != base.count:
            yield reason, mask
            continue
        areas = (probs > 0.5).sum((1, 2))
        j = np.argmax(np.where(visible, areas, -1))
        if areas[j] > limit:
            yield "partial", restore(region.shape, points[j], r, probs[j])
            continue
        flags = conflicts(base.encoder(x[visible][None]), base.settings)[0]
        yield (
            ("exchange" if flags.any() else "cleared"),
            project(region.shape, points[visible], flags, r),
        )
