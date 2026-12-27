"""Find detail that predicts an appearance group outside dominant color regions."""

import cv2 as cv
import numpy as np
import torch

from .site_hide import detail, fit, score


def location(x, labels, hidden):
    # Compare local edge energy, not absolute colors.
    energy = x[:, 0].abs().numpy()
    profiles = np.stack([energy[labels == j].mean(0) for j in np.unique(labels)])
    signal = profiles.std(0)
    distance = cv.distanceTransform((~hidden).astype("uint8"), cv.DIST_L2, 5)
    field = cv.blur(signal, (9, 9)) * distance.clip(0, 12)
    if field.max() <= 0:
        return None
    return np.unravel_index(field.argmax(), field.shape)


def crop(x, center, radius=16):
    y, z = center
    padded = torch.nn.functional.pad(x, (radius,) * 4)
    return padded[:, :, y : y + 2 * radius, z : z + 2 * radius].contiguous()


def compare(train, query, labels, center, hidden, means, strong, seed):
    x = crop(detail(train, hidden), center)
    net = fit(x, labels, seed)
    z = crop(detail(query, hidden), center)
    return score(net, z, means, strong, query)


def select(x, labels):
    """Choose the best location by out-of-fold group prediction on normal images."""
    from scipy.spatial.distance import cdist

    y = np.eye(int(labels.max()) + 1)[labels]
    folds = np.random.default_rng(42).permutation(len(x)) % 3
    best = None
    for i in range(8, x.shape[-2], 16):
        for j in range(8, x.shape[-1], 16):
            patches = crop(x, (i, j)).abs()
            v = torch.nn.functional.avg_pool2d(patches, 4).flatten(1).numpy()
            if v.max() == 0:
                continue
            d = cdist(v, v, "sqeuclidean")
            kernel = np.exp(-d / max(np.median(d), 1e-6))
            correct = 0
            for f in range(3):
                a = folds != f
                w = np.linalg.solve(kernel[a][:, a] + 0.1 * np.eye(a.sum()), y[a])
                correct += int(((kernel[~a][:, a] @ w).argmax(1) == labels[~a]).sum())
            if best is None or correct > best[0]:
                best = correct, (i, j)
    return best


def local(images, center):
    # Local contrasts at the selected site with no absolute color channel.
    return crop(detail(images, np.zeros(images.shape[1:3], bool)), center, 20)


def learn(x, labels, seed, steps=400):
    from torch import nn

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        y = torch.as_tensor(labels, dtype=torch.long)
        net = nn.Sequential(
            nn.Conv2d(1, 12, 5, stride=2),
            nn.ReLU(),
            nn.Conv2d(12, 16, 3),
            nn.ReLU(),
            nn.Conv2d(16, 24, 3),
            nn.ReLU(),
            nn.Conv2d(24, int(y.max()) + 1, 1),
            nn.AdaptiveMaxPool2d(1),
            nn.Flatten(),
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.004)
        for _ in range(steps):
            i = torch.randint(len(x), (24,))
            block = x[i]
            shifts = torch.randint(-3, 4, (2,)).tolist()
            block = torch.roll(block, shifts, (-1, -2)) * (
                0.6 + 0.8 * torch.rand(len(i), 1, 1, 1)
            )
            pred = net(block)
            loss = nn.functional.cross_entropy(pred, y[i])
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net.eval()


@torch.no_grad()
def evidence(net, x, labels, z):
    """Match the 13 by 13 receptive field behind the winning response."""
    import torch.nn.functional as F

    def patches(batch, classes=None):
        scores = net[:-2](batch).flatten(2)
        i = torch.arange(len(batch))
        if classes is None:
            classes = scores.amax(2).argmax(1)
        loc = scores[i, classes].argmax(1)
        tiles = F.unfold(batch, 13, stride=2).transpose(1, 2)
        return F.normalize(tiles[i, loc]), classes, scores.amax(2)

    refs, groups, logits = patches(x, torch.as_tensor(labels))
    obs, pred, values = patches(z)
    similarity = (obs @ refs.T).masked_fill(pred[:, None] != groups[None, :], -1)
    closest = similarity.max(1).values
    dist = torch.cdist(values, logits).masked_fill(
        pred[:, None] != groups[None, :], torch.inf
    )
    return torch.stack([closest, -dist.min(1).values], 1).numpy()


def flags(scores, n, strict=False, support=()):
    a = np.asarray(scores)
    if (
        a.ndim != 2
        or a.shape[1] not in (3, 5, 6)
        or n < 2
        or n >= len(a)
        or not np.isfinite(a).all()
    ):
        raise ValueError("Invalid comparison")
    limit = a[:n, 0].max()
    if strict:
        limit = max(limit, 1 - a[:n, 1].max())
    accept = (a[n:, 2] > 0) & (a[n:, 0] > limit)
    for index in support:
        accept &= a[n:, index] >= a[:n, index].min()
    return accept


def inspect(train, validation, photos, prior, strict=False, support=(3, 5)):
    """Find conflicting variants using normal images and previous masks."""
    from .discovery import appearance_modes
    from .site_hide import describe, split

    train = np.stack([describe(im) for im in train])
    labels = appearance_modes(train)
    if len(np.unique(labels)) < 2:
        return list(prior)
    means, variation, strong, hidden = split(train, labels)
    chosen = select(detail(train, hidden), labels)
    if chosen is None:
        return list(prior)
    center = chosen[1]
    query = np.stack([describe(im) for batch in (validation, photos) for im in batch])
    x = local(train, center)
    z = local(query, center)
    alarms = np.ones(len(query) - len(validation), bool)
    for seed in (42, 7):
        model = learn(x, labels, seed)
        values = np.column_stack(
            [
                score(model, z, means, strong, query),
                evidence(model, x, labels, z),
                familiarity(query, means, strong),
            ]
        )
        alarms &= flags(values, len(validation), strict, support)
    return [
        cv.resize(variation, m.shape[::-1]) > 0.2 * variation.max() if alarm else m
        for m, alarm in zip(prior, alarms, strict=True)
    ]


def familiarity(query, means, strong):
    """Measure whether the dominant colors themselves are familiar."""
    return -np.stack(
        [np.square(query[:, strong] - m[strong]).mean((1, 2)) for m in means], 1
    ).min(1)
