"""Distinguish a missing member from displacement of an entire pair."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .site_span_votes import gap, measure_link

POLICIES = ("attachments", "direct", "neural", "neural_review")


def summaries(x, left, right):
    return np.stack(
        [
            f(chunk, axis=1)
            for chunk in (x[:, :left], x[:, left:right], x[:, right:])
            for f in (np.max, np.sum)
        ],
        1,
    ).astype("f")


def train_joint(p, left, right, n, seed):
    """Weak traces can survive removal. Keep partial peaks and extra central material as negatives."""
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        orig = p[:n].copy()
        cap = orig[:, left:right].max()
        a = orig.copy()
        a[:, :left] = np.minimum(a[:, :left], cap)
        b = orig.copy()
        b[:, right:] = np.minimum(b[:, right:], cap)
        both = np.zeros_like(orig)
        shifted = []
        for row in orig:
            side = (
                row[:left].argmax()
                if rng.random() < 0.5
                else row[right:].argmax() + right
            )
            shift = rng.integers(left, right) - side
            new = np.roll(row, shift)
            if shift > 0:
                new[:shift] = 0
            else:
                new[shift:] = 0
            shifted.append(new)
        extra = orig.copy()
        extra[:, left:right] = np.maximum(
            extra[:, left:right], np.stack(shifted)[:, left:right]
        )
        partial = orig.copy()
        for row in partial:
            side = row[:left] if rng.random() < 0.5 else row[right:]
            ids = np.flatnonzero(side >= side.max() * 0.5)
            side[ids[rng.permutation(len(ids))[1:]]] = 0
        data = np.concatenate([orig, a, b, both, shifted, extra, partial])
        x = torch.from_numpy(summaries(data, left, right))
        y = torch.tensor([0, 1, 2, 3, 3, 0, 0]).repeat_interleave(n)
        scale = x.max(0).values.clamp_min(1)
        net = nn.Sequential(nn.Linear(6, 32), nn.SiLU(), nn.Linear(32, 4))
        opt = torch.optim.AdamW(net.parameters(), lr=0.01)
        for _ in range(300):
            idx = torch.randint(len(x), (256,))
            loss = F.cross_entropy(net(x[idx] / scale), y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        return (
            net(torch.from_numpy(summaries(p, left, right)) / scale)
            .softmax(1)
            .detach()
            .numpy()
        )


def direct(profile, sizes, left, right, h):
    """Threshold control using the separation between center and side peaks."""
    middle = profile[:, left:right].max(1)
    weak = sizes <= middle[:h].max()
    label = weak[:, 0].astype(int) + 2 * weak[:, 1]
    area = summaries(profile, left, right)[:, [1, 5]]
    displaced = (middle >= sizes[:h].min()) & (area < area[:h].min(0)).any(1)
    label[displaced] = 3
    return label


def render(labels, fg, sizes, left, right, n, h):
    masks = np.zeros_like(fg[h:])
    masks[labels[h:] == 3] = True
    for side, (lo, hi) in enumerate(((0, left), (right, fg.shape[2]))):
        for i in np.flatnonzero(labels[h:] == side + 1):
            # Retrieve normal shapes with similar surviving partner size.
            distance = abs(sizes[:n, 1 - side] - sizes[h + i, 1 - side])
            match = distance <= np.quantile(distance, 0.1)
            freq = fg[:n, :, lo:hi][match].mean(0)
            masks[i, :, lo:hi] = freq > freq.max() / 4
    return masks


def compare(images, ref, n, m, seed):
    h = n + m
    bounds = gap(ref)
    empty = np.zeros((len(images) - h, 2, *images.shape[1:3]), bool)
    stable = np.zeros(len(empty), bool)
    if bounds is None or bounds[1] <= 0 or bounds[2] >= images.shape[2 - bounds[0]]:
        return empty, stable, 1.0
    ax, _, fg, profile, sizes, left, right = measure_link(images, ref, n)
    if profile[:h, left:right].max() >= sizes[:h].min():
        return empty, stable, 1.0
    probs = train_joint(profile, left, right, n, seed)
    learned = probs.argmax(1)
    if learned[:h].any():
        return empty, stable, 1.0
    control = direct(profile, sizes, left, right, h)
    out = np.stack(
        [render(labels, fg, sizes, left, right, n, h) for labels in (control, learned)],
        1,
    )
    features = summaries(profile, left, right)
    stable = (
        (probs[h:, 0] >= probs[:h, 0].min())
        & (features[h:] >= features[:h].min(0)).all(1)
        & (features[h:] <= features[:h].max(0)).all(1)
    )
    return (out.transpose(0, 1, 3, 2) if ax else out), stable, fg[:h].mean((1, 2)).max()


def combine(previous, counts, stable, max_area, conflicts):
    """Review only broad warnings without independent relationship evidence."""
    base = previous[:, None]
    updates = np.where(counts[:, :, :1] > 0, counts, base)
    review = updates[:, 1].copy()
    remove = stable & ~conflicts & (review[:, 0] > max_area) & (counts[:, 1, 0] == 0)
    review[remove, 0] = review[remove, 2] = 0
    return np.concatenate([base, updates, review[:, None]], 1)
