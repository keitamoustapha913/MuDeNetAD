"""Fit partial views of a recurring component and verify which end survived."""

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .shared_dense_extension import poses
from .shared_dense_objects import objects
from .shared_dense_resident import examples


def dictionary(template):
    y, x = np.indices(template.shape)
    rows = []
    for cut in np.flatnonzero(template.sum(0) > 0):
        for sign in [1, -1]:
            b = template * (sign * (x - cut) >= 0)
            if 0.3 * template.sum() <= b.sum() <= 0.94 * template.sum():
                rows.append((b, cut, sign))
    rows.append((template, 0, 0))
    bank = []
    desc = []
    for b, cut, sign in rows:
        center = np.array([(b * x).sum(), (b * y).sum()]) / b.sum()
        for angle in range(0, 360, 5):
            mat = cv.getRotationMatrix2D(tuple(center), angle, 1)
            mat[:, 2] += 16 - center
            bank.append(cv.warpAffine(b, mat, (33, 33)))
            desc.append((mat, cut, sign))
    return np.stack(bank).reshape(len(bank), -1), desc


def observations(mask):
    centers, _, labels, keep = objects(mask)
    for pt, j in zip(centers, keep, strict=True):
        yield cv.getRectSubPix((labels == j).astype("f"), (33, 33), tuple(pt)), pt


def matches(x, bank):
    scores = (
        2
        * (x @ bank.T)
        / ((x * x).sum(1)[:, None] + (bank * bank).sum(1)).clip(min=1e-6)
    )
    return scores, scores.max(1) - scores[:, -72:].max(1)


def transform(center, mat):
    return np.c_[mat[:, :2] * 2, 2 * (center + mat[:, 2] - 16) + 0.5]


def patch(gray, mat):
    return cv.warpAffine(
        gray, mat, (54, 41), flags=cv.WARP_INVERSE_MAP | cv.INTER_LINEAR
    )


def views(gray, mask):
    for a in poses(mask):
        # The crop center is (24,24) at full resolution and (20,20) here.
        inv = cv.invertAffineTransform(a)
        for sign in [1, -1]:
            mat = inv[:, :2] * (2 * sign)
            yield patch(
                gray, np.c_[mat, inv @ np.array([24, 24, 1]) - mat @ np.array([20, 20])]
            )


def encode(x):
    return (
        torch.tensor(x[:, 15:26, 31:48].copy())
        .float()
        .flatten(1)
        .sub(26)
        .div(64)
        .clamp(0, 1)
    )


@torch.random.fork_rng(devices=[])
def train(crops, seed, steps=400):
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(187, 32), nn.SiLU(), nn.Linear(32, 1))
    opt = torch.optim.AdamW(net.parameters(), lr=0.002)
    x = encode(crops)
    labels = (torch.arange(len(x)) % 2 == 0).float()
    for _ in range(steps):
        k = torch.randint(len(x), (64,))
        loss = nn.functional.binary_cross_entropy_with_logits(
            net(x[k])[:, 0], labels[k]
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


def learn(masks, images, seed):
    typical, t, _ = examples(masks)
    template = t[:, ::-1].copy()
    crops = np.stack(
        [z for im, m in zip(images, masks, strict=True) for z in views(im, m)]
    )
    median = np.median(crops[::2], axis=0)
    full = np.zeros_like(median, dtype="f")
    full[:, : template.shape[1]] = template
    # Keep the faint continuation connected to the bright body.
    end = np.flatnonzero(template.sum(0) > 0)[-1]
    _, labels = cv.connectedComponents((median > 1.5 * np.median(median)).astype("B"))
    label = labels[20, end]
    if label:
        extension = (labels == label).astype("B")
        full[:, end + 1 :] = extension[:, end + 1 :]
    return typical, template, full, train(crops, seed)


def project(template, center, entry, shape):
    mat, cut, sign = entry
    pred = template.copy()
    pred[:, (np.arange(pred.shape[1]) - cut) * sign >= 0] = 0
    return cv.warpAffine(pred, transform(center, mat), shape[::-1]) > 0.35


@torch.no_grad()
def choices(scores, desc, center, gray, net):
    sign = np.array([v[2] for v in desc])
    best = scores.argmax()
    if not sign[best]:
        raise ValueError("Expected a partial match")
    candidates = np.flatnonzero((sign == 1) & (scores >= scores[best] - 0.08))
    opposite = np.where(sign == -1, scores, -1).argmax()
    if not len(candidates):
        return best, opposite, opposite, opposite
    crops = np.stack([patch(gray, transform(center, desc[k][0])) for k in candidates])
    strength = (crops[:, 18:23, 31:46].max(1) > 46).mean(1)
    confidence = net(encode(crops))[:, 0].sigmoid().numpy()

    def pick(values):
        adjusted = scores[candidates] + 0.08 * (2 * values - 1)
        j = adjusted.argmax()
        return candidates[j] if adjusted[j] > scores[opposite] else opposite

    return best, pick(strength), pick(confidence), pick((strength + confidence) / 2)
