"""Recognize complete components from both ends before comparing their lengths."""

import cv2 as cv
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import extent_sets as ext
from .data import read

POLICIES = ("joint_item", "bright_end", "learned_end")


def ends(view):
    # The proposal builder emits adjacent opposite orientations.
    x = view[3]
    return np.stack([x[:, :, :16], x[np.arange(len(x)) ^ 1, ::-1, :16]], 1)


@torch.random.fork_rng(devices=[])
def learn(views, expected, seed):
    """Use recurring sizes as weak labels. Omit ambiguous lengths."""
    x = torch.from_numpy(np.concatenate([ends(v) for v in views]))
    r = np.concatenate([v[0] for v in views])
    delta = abs(r[:, :1] / expected - 1).min(1)
    pos = x[delta < 0.05]
    neg = x[delta > 0.1]
    if not len(pos) or not len(neg):
        return None
    torch.manual_seed(seed)
    net = nn.Sequential(
        nn.Conv2d(2, 12, 3, 2, 1),
        nn.SiLU(),
        nn.Conv2d(12, 16, 3, 2, 1),
        nn.SiLU(),
        nn.Flatten(),
        nn.Linear(16 * 5 * 4, 1),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    for _ in range(350):
        a = torch.cat([part[torch.randint(len(part), (64,))] for part in (pos, neg)])
        pred = net(a + 0.07 * torch.randn_like(a)).flatten()
        loss = F.softplus(-pred[:64]).mean() + F.softplus(pred[64:]).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


def duplicate(view, score, expected):
    """Pool support across contrast levels without double-counting orientations."""
    rows, _, directions, _ = view
    delta = abs(rows[:, :1] / expected - 1)
    ids = np.flatnonzero(delta.min(1) < 0.06)[::2]
    if len(ids) < 2:
        return 0, None
    rows = rows[ids]
    labels = delta[ids].argmin(1)
    weights = score.reshape(-1, 2).mean(1)[ids // 2]
    c = rows[:, 2:4]
    dist = np.linalg.norm(c[:, None] - c, axis=2)
    a = directions[ids] * rows[:, :1] / 2
    err = np.minimum(
        np.linalg.norm(a[:, None] - a, axis=-1), np.linalg.norm(a[:, None] + a, axis=-1)
    )
    agree = dist + err < expected.min() * 0.15
    strength = agree @ np.logaddexp(weights, 0)
    best = strength.argmax()
    valid = dist[best] > expected.min() * 0.32
    j = (strength * valid).argmax()
    if not valid[j] or labels[best] != labels[j]:
        return 0, None
    return strength[j], ids[[best, j]]


def outline(view, ids, expected, shape, weights):
    _, origin, direction, _ = view
    mask = np.zeros(shape, "B")
    for index in ids:
        i = index + int(weights[index + 1] > weights[index])
        side = direction[i, ::-1] * [1, -1] * expected.min() * 0.1
        lo, hi = expected
        corners = [
            origin[i] + direction[i] * t + sign * side
            for t, sign in [(lo, 1), (hi, 1), (hi, -1), (lo, -1)]
        ]
        cv.fillConvexPoly(mask, np.rint(corners).astype("i"), 1)
    return mask > 0


def inspect(root, paths, areas, reviewer, seed):
    expected = np.asarray(reviewer.sizes)
    if len(expected) != 2 or min(expected) <= 0:
        return

    def observe(path):
        image = read(path)
        return ext.crops(image, ext.proposals(image), expected.min())

    train = [observe(p) for p in sorted(root.glob("train/good/*.png"))[::3]]
    held = [observe(p) for p in sorted(root.glob("validation/good/*.png"))]
    if not train or not held:
        return
    net = learn(train, expected, seed)
    examples = [p for v in train if (p := ext.examples(v, expected)) is not None]
    if net is None or not examples or not any(len(p[1]) for p in examples):
        return
    forward = ext.learn(examples, seed)

    @torch.no_grad()
    def measure(view):
        if not len(view[0]):
            return 0, None
        scores = net(torch.from_numpy(ends(view))).flatten().numpy()
        return duplicate(view, scores, expected)

    limit = max(measure(v)[0] for v in train + held)
    for path, area in zip(paths, areas, strict=True):
        if area:
            yield None, None
            continue
        view = observe(path)
        strength, ids = measure(view)
        if strength <= limit:
            yield None, None
            continue
        x = view[3]
        with torch.no_grad():
            learned = forward(torch.from_numpy(x[:, None, :, :20])).flatten().numpy()
        shape = read(path).shape[:2]
        yield tuple(
            outline(view, ids, expected, shape, w)
            for w in (x[:, :, 5:9].mean((1, 2)), learned)
        )
