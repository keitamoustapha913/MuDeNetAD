"""Learn to localize missing sections along the inward edge of a paired part."""

from itertools import chain

import numpy as np
import torch
from torch import nn

from . import reciprocal_cut
from .reciprocal_tilt import color_cut, support_mask


def profile(mask):
    """Normalize height while retaining the native bounds for projection."""
    rows = np.flatnonzero(mask.any(1))
    if len(rows) < 2:
        return None
    edge = mask.shape[1] - 1 - mask[rows, ::-1].argmax(1)
    left = mask[rows].argmax(1).min()
    depths = np.interp(np.linspace(rows[0], rows[-1], 64), rows, edge.max() - edge)
    return depths, (rows[0], rows[-1] + 1, left, edge.max() + 1)


def predict(profiles, n, scale, seed, steps=150):
    """Train on artificial recesses in healthy profiles. Return per-row logits."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        x = torch.tensor(profiles, dtype=torch.float32) / scale
        net = nn.Sequential(
            nn.Conv1d(1, 12, 5, padding=2),
            nn.SiLU(),
            nn.Conv1d(12, 12, 5, padding=2),
            nn.SiLU(),
            nn.Conv1d(12, 1, 3, padding=1),
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.01)
        for _ in range(steps):
            a = x[torch.randint(n, (64,))]
            length = torch.randint(2, 33, (64, 1))
            left = torch.floor((65 - length) * torch.rand((64, 1)))
            rows = torch.arange(64)
            mask = (rows >= left) & (rows < left + length)
            b = a + mask * (0.3 + 0.7 * torch.rand(64, 1))
            logits = net(b[:, None])[:, 0]
            loss = nn.functional.binary_cross_entropy_with_logits(logits, mask.float())
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            return net(x[:, None])[:, 0].numpy()


def project(view, bounds, scores):
    top, bottom, left, right = bounds
    active = np.interp(np.linspace(0, 63, bottom - top), np.arange(64), scores) > 0
    runs = np.flatnonzero(np.diff(np.r_[False, active, False])).reshape(-1, 2)
    if len(runs):
        start, end = max(runs, key=lambda run: run[1] - run[0])
        view[top + start : top + end, left:right] = True


def compare(train, val, test, axis, width, baseline, seed):
    cut = color_cut(train)
    k = len(train) + len(val)
    records = []
    samples = []
    for i, raw in enumerate(chain(train, val, test)):
        if i >= k and np.any(baseline[i - k]):
            continue
        image = raw.swapaxes(0, 1) if axis else raw
        for flip, side in enumerate((image, image[:, ::-1])):
            item = profile(support_mask(side, cut, width))
            if item is not None:
                records.append((i, flip, *item))
                samples.append(reciprocal_cut.sample(side, item[1], cut))
    n = sum(i < len(train) for i, *_ in records)
    healthy = sum(i < k for i, *_ in records)
    if n < 8 or healthy == len(records):
        return {}
    scale = np.median([right - left for *_, (_, _, left, right) in records[:n]])
    depths = np.stack([d for _, _, d, _ in records])
    logits = predict(depths, n, scale, seed)
    cut_scores = reciprocal_cut.predict(samples, n, seed)
    varied = reciprocal_cut.predict(samples, n, seed, augment=True)
    covered = reciprocal_cut.predict(samples, n, seed, augment=True, occlude=True)
    # Control: a sustained drop deeper than every healthy eight-sample window.
    sustained = (
        np.lib.stride_tricks.sliding_window_view(depths, 8, axis=1).min(2).max(1)
    )
    limit = sustained[:healthy].max()
    changes = {}
    for label, alarm, scores in [
        ("covered", covered.max(1) > max(0, covered[:healthy].max()), covered),
        ("varied", varied.max(1) > max(0, varied[:healthy].max()), varied),
        ("cut", cut_scores.max(1) > max(0, cut_scores[:healthy].max()), cut_scores),
        ("depth", sustained > limit, depths - limit),
        ("neural", logits.max(1) > max(0, logits[:healthy].max()), logits),
    ]:
        maps = {}
        for j in np.flatnonzero(alarm):
            i, flip, _, bounds = records[j]
            index = i - k
            result = maps.setdefault(index, np.zeros(test[index].shape[:2], bool))
            view = result.T if axis else result
            project(view[:, ::-1] if flip else view, bounds, scores[j])
        changes[label] = {i: m for i, m in maps.items() if m.any()}
    return changes
