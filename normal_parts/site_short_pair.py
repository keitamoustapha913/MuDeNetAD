"""Recognize both ends of a short component and infer the missing span."""

import cv2 as cv
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import extent_sets as ext
from . import site_end_pair as pair
from .data import read
from .site_contour_inventory import locate

POLICIES = ("learned_end", "one_short", "partner_support")


def observe(image, scale):
    rows = ext.proposals(image, min_ratio=1.65)
    short = rows[(rows[:, 0] >= scale * 0.55) & (rows[:, 0] < scale * 0.87)]
    return ext.crops(image, short, scale)


@torch.random.fork_rng(devices=[])
def learn(views, short, expected, forward, seed):
    """Learn the order of the two ends without observing the middle."""
    rows = np.concatenate([v[0] for v in views])
    x = np.concatenate([pair.ends(v) for v in views])
    with torch.no_grad():
        heads = torch.from_numpy(np.concatenate([v[3][:, None, :, :20] for v in views]))
        score = forward(heads).flatten().numpy()
    good = (abs(rows[:, :1] / expected - 1).min(1) < 0.05) & (
        score > score[np.arange(len(score)) ^ 1]
    )
    fragments = np.concatenate([pair.ends(v) for v in short])
    if not good.any() or not len(fragments):
        return None
    samples = [
        torch.from_numpy(z[:, :, :, :12])
        for z in (x[good], x[np.flatnonzero(good) ^ 1], fragments)
    ]
    torch.manual_seed(seed)
    net = nn.Sequential(
        nn.Conv2d(2, 12, 3, 2, 1),
        nn.SiLU(),
        nn.Conv2d(12, 16, 3, 2, 1),
        nn.SiLU(),
        nn.Flatten(),
        nn.Linear(16 * 5 * 3, 1),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    for _ in range(350):
        a = torch.cat(
            [
                part[torch.randint(len(part), (count,))]
                for part, count in zip(samples, (64, 32, 32), strict=True)
            ]
        )
        pred = net(a + 0.07 * torch.randn_like(a)).flatten()
        loss = F.softplus(-pred[:64]).mean() + F.softplus(pred[64:]).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


def support(view, scores, tolerance):
    if not len(scores):
        return 0, None
    rows, start, direction, _ = view
    end = start + direction * rows[:, :1]
    near = (np.linalg.norm(start[:, None] - start, axis=-1) < tolerance) & (
        np.linalg.norm(end[:, None] - end, axis=-1) < tolerance
    )
    votes = near @ np.logaddexp(scores, 0)
    j = votes.argmax()
    return votes[j], np.flatnonzero(near[j])


def propose(view, scores, rows, expected, shape, limit, unit, area, *, refine=None):
    strength, ids = support(view, scores, round(unit * 0.65))
    if strength <= limit or locate(rows, expected) is not None:
        return None, None
    spans, start, direction, _ = view
    far = np.linalg.norm(start - start[ids[0]], axis=1) > expected.min() * 0.4
    other, second = support(view, np.where(far, scores, -100), round(unit * 0.65))
    counts = (abs(rows[:, :1] / expected - 1) < 0.06).sum(0)

    def mark(idx, stop):
        origin = np.median(start[idx], 0)
        axis = np.median(direction[idx], 0)
        axis = axis / np.linalg.norm(axis)
        length = np.median(spans[idx, 0])
        if refine is not None:
            axis = refine(origin, axis, length)
        side = axis[::-1] * [1, -1] * expected.min() * 0.1
        corners = [
            origin + axis * t + sg * side
            for t, sg in [(length, 1), (stop, 1), (stop, -1), (length, -1)]
        ]
        return (
            cv.fillConvexPoly(np.zeros(shape, "B"), np.rint(corners).astype("i"), 1) > 0
        )

    single = (
        None
        if 0 < area <= max(expected) * unit
        else mark(ids, expected[counts.argmin()])
    )
    if other > limit * 0.5 and counts.max() < 4:
        return single, mark(ids, max(expected)) | mark(second, max(expected))
    return single, single


def inspect(root, paths, areas, reviewer, seed, *, align=None):
    expected = np.asarray(reviewer.sizes)
    if len(expected) != 2 or min(expected) <= 0 or reviewer.unit < 2:
        return
    scale = min(expected)
    train = []
    short = []
    for path in sorted(root.glob("train/good/*.png"))[::3]:
        im = read(path)
        train.append(ext.crops(im, ext.proposals(im), scale))
        short.append(observe(im, scale))
    examples = [p for v in train if (p := ext.examples(v, expected)) is not None]
    if not examples or not any(len(p[1]) for p in examples):
        return
    net = learn(train, short, expected, ext.learn(examples, seed), seed)
    if net is None:
        return

    @torch.no_grad()
    def score(v):
        return (
            net(torch.from_numpy(pair.ends(v)[:, :, :, :12])).flatten().numpy()
            if len(v[0])
            else np.empty(0)
        )

    held = [observe(read(p), scale) for p in sorted(root.glob("validation/good/*.png"))]
    if not held:
        return
    limit = max(
        support(v, score(v), round(reviewer.unit * 0.65))[0] for v in short + held
    )
    for path, area in zip(paths, areas, strict=True):
        im = read(path)
        v = observe(im, scale)
        rows = ext.crops(im, ext.proposals(im), scale)[0][::2]
        yield propose(
            v,
            score(v),
            rows,
            expected,
            im.shape[:2],
            limit,
            reviewer.unit,
            area,
            refine=align(im) if align else None,
        )
