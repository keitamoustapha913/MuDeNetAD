"""Learn extended changes between normal appearance groups away from moving parts."""

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .detector import box_mask


def visible(shape, parts, points):
    mask = np.ones(shape, bool)
    for a, p in zip(parts, points, strict=True):
        mask &= ~box_mask(shape, p, np.array(a.box[2:]) // 2)
    return mask


def references(train, labels, parts):
    counts = np.zeros((len(np.unique(labels)), *train.shape[1:3]), "f")
    sums = np.zeros((*counts.shape, 3), "f")
    for i, (im, k) in enumerate(zip(train, labels, strict=True)):
        mask = visible(im.shape[:2], parts, [a.poses[i] for a in parts])
        counts[k] += mask
        sums[k] += im * mask[:, :, None]
    return np.stack(
        [
            cv.inpaint(
                np.uint8(x / c.clip(1)[:, :, None]), np.uint8(c < 5), 5, cv.INPAINT_NS
            ).astype("f")
            for x, c in zip(sums, counts, strict=True)
        ]
    )


def surroundings(diff, mask, window):
    weight = cv.blur(mask.astype("f"), window)
    return cv.blur(diff * mask[:, :, None], window) / weight.clip(0.01)[:, :, None]


def features(im, ref, mask, window):
    diff = cv.blur(im.astype("f") - ref, (7, 7))
    context = surroundings(diff, mask, window)
    return np.concatenate([diff[mask], context[mask], ref[mask] - 128], 1) / 40


@torch.random.fork_rng(devices=[])
def learn(samples, seed):
    torch.manual_seed(seed)
    x = torch.tensor(samples, dtype=torch.float32)
    net = nn.Sequential(
        nn.Linear(9, 24), nn.SiLU(), nn.Linear(24, 16), nn.SiLU(), nn.Linear(16, 1)
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.006)
    for _ in range(650):
        a = x[torch.randint(len(x), (512,))]
        sim = a[:, :9].clone()
        sim[:, :6] += a[:, 9:] * (0.12 + torch.rand(len(a), 1) ** 2 * 0.88)
        loss = (
            nn.functional.softplus(net(a[:, :9])).mean()
            + nn.functional.softplus(-net(sim)).mean()
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


def fit(train, labels, parts, region, val, val_matches, modes):
    refs = references(train, labels, parts)
    # Pool across the short axis of the discovered scene.
    _, _, w, h = cv.boundingRect(region.astype("B"))
    window = (
        (w | 1, max(3, round(h * 0.05) | 1))
        if w < h
        else (max(3, round(w * 0.05) | 1), h | 1)
    )
    rng = np.random.default_rng(42)
    rows = []
    for i in range(0, len(train), 3):
        k = labels[i]
        mask = region & visible(region.shape, parts, [a.poses[i] for a in parts])
        x = features(train[i], refs[k], mask, window)
        other = (k + 1 + rng.integers(len(refs) - 1)) % len(refs)
        shift = refs[other] - refs[k]
        local = surroundings(shift, mask, window)
        rows.append(np.column_stack([x, shift[mask] / 40, local[mask] / 40])[::50])
    samples = np.vstack(rows)
    if not len(samples):
        return None
    nets = [learn(samples, s) for s in (42, 7)]

    @torch.no_grad()
    def predict(im, k, matches):
        mask = region & visible(region.shape, parts, [p for s, p in matches])
        x = torch.from_numpy(features(im, refs[k], mask, window))
        result = []
        for net in nets:
            out = np.zeros_like(region)
            out[mask] = net(x).sigmoid().numpy()[:, 0] > 0.95
            result.append(out)
        return result

    limits = np.maximum(
        0.4 * region.sum(),
        np.max(
            [
                [m.sum() for m in predict(im, k, row)]
                for (im, _), k, row in zip(val, modes, val_matches, strict=True)
            ],
            axis=0,
        ),
    )

    def extend(im, k, matches, prior):
        if not prior.any() or prior.sum() >= region.sum():
            return [prior] * 2
        return [
            m
            if m.sum() > max(limit, prior.sum())
            and (m & prior).sum() > 0.5 * prior.sum()
            else prior
            for m, limit in zip(predict(im, k, matches), limits, strict=True)
        ]

    return extend
