"""Find repeated components by testing neural color features for stable counts."""

from collections import Counter
from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn


def fit(train, seed, steps=400):
    x = torch.from_numpy(train.reshape(-1, 3))
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        encoder = nn.Sequential(
            nn.Linear(3, 24), nn.SiLU(), nn.Linear(24, 12), nn.SiLU()
        )
        net = nn.Sequential(encoder, nn.Linear(12, 3))
        opt = torch.optim.AdamW(net.parameters(), lr=0.01)
        for _ in range(steps):
            sample = x[torch.randint(len(x), (512,))]
            noisy = sample + torch.randn(len(sample), 1) * 0.025
            loss = (net(noisy) - sample).square().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    return encoder.eval()


def objects(mask):
    _, labels, stats, centers = cv.connectedComponentsWithStats(mask.astype("B"))
    sizes = stats[1:, 4]
    keep = np.flatnonzero(sizes >= max(2, 0.25 * sizes.max(initial=0))) + 1
    return centers[keep], sizes[keep - 1], labels, keep


@dataclass
class Proposal:
    channel: int
    sign: int
    cut: float
    count: int
    matches: int
    valid: int

    def segment(self, features):
        return self.sign * features[..., self.channel] > self.sign * self.cut


def proposals(features, n):
    for k in range(features.shape[-1]):
        v = features[..., k]
        x = v[:n]
        lo, hi = float(x.min()), float(x.max())
        if hi - lo < 1e-6:
            continue
        bins = np.rint((x - lo) * (255 / (hi - lo))).astype("B")
        threshold = cv.threshold(bins.reshape(-1, 1), 0, 1, cv.THRESH_OTSU)[0]
        cut = lo + (threshold + 0.5) * (hi - lo) / 255
        for sign in (-1, 1):
            rows = [len(objects(a)[0]) for a in sign * v > sign * cut]
            count, matches = Counter(rows[:n]).most_common(1)[0]
            if count >= 2:
                yield Proposal(k, sign, cut, count, matches, rows[n:].count(count))


def choose(features, n):
    options = [
        p
        for p in proposals(features, n)
        if p.matches >= 0.8 * n and p.valid >= 0.8 * (len(features) - n)
    ]
    return max(options, key=lambda p: (p.matches + p.valid, p.count), default=None)


@torch.no_grad()
def encode(net, x):
    if net is None:
        return np.ptp(x, axis=-1, keepdims=True)
    return torch.cat([net(batch) for batch in torch.from_numpy(x).split(16)]).numpy()


def layout(masks, n, count):
    from .shared_mobile_sites import align, amounts, grid

    sets = [objects(m)[0] for m in masks[:n]]
    centers, _ = align(np.stack([s for s in sets if len(s) == count]))
    coords = grid(masks.shape[1:])
    ids = ((coords[:, :, None] - centers) ** 2).sum(-1).argmin(-1)
    sizes = np.stack([amounts(m, ids) for m in masks])
    typical = np.median(sizes[:n], axis=0)
    if np.any(typical == 0):
        return None
    return ids, sizes / typical


def outlines(masks, ids, ratios, n):
    low, high = ratios[:n].min(), ratios[:n].max()
    missing = (ratios < low)[:, ids]
    excess = (ratios > high)[:, ids] & masks
    return missing | excess


def detect(train, images, nvalid, net):
    n = len(train)
    features = encode(net, np.concatenate([train, images[:nvalid]]))
    proposal = choose(features, n)
    if proposal is None:
        return None, None, False
    masks = proposal.segment(features)
    if len(images) > nvalid:
        unseen = proposal.segment(encode(net, np.stack(images[nvalid:])))
        masks = np.concatenate([masks, unseen])
    result = layout(masks, n, proposal.count)
    if result is None:
        return proposal, None, False
    ids, ratios = result
    pred = outlines(masks, ids, ratios, n + nvalid)
    from .shared_mobile_sites import amounts

    size = np.stack([amounts(m, ids) for m in masks[: n + nvalid]])
    # Could every site hold the same kind of object?
    similar = size.min(0).max() <= size.max(0).min()
    return proposal, pred[n:], bool(similar)
