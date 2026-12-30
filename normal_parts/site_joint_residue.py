"""Find material left after assigning distinct candidates to learned component shapes."""

from itertools import permutations

import cv2 as cv
import numpy as np
import torch
from torch import nn

from . import extent_dense
from .texture_residual import hull

METHODS = ("expanded", "independent", "joint", "closed", "convex", "duplicate")


def span_masks(span, image, points, model):
    scores, ends, grid = extent_dense.observe(image, span.dense)
    patterns = span.dense[-1]
    masks = np.zeros((len(grid), len(patterns), *image.shape[:2]), "B")
    for k, pattern in enumerate(patterns):
        for contour in cv.findContours(
            pattern, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE
        )[0]:
            u, v = contour[:, 0].T
            for j, row in enumerate(grid):
                cv.fillPoly(masks[j, k], [np.int32(np.rint(row[v, u]))], 1)
    compact = np.zeros(image.shape[:2], "B")
    for _, x, y in points[: model.population.count]:
        cv.circle(compact, (int(x), int(y)), len(model.pattern) // 2, 1, -1)
    return scores, ends, masks, compact


def assign(scores, ends, masks, expected):
    """Match the two learned span types, penalizing duplicate coverage."""
    y = masks[:, :, ::2, ::2].astype(bool)
    merit = scores[:, None] - 0.1 * np.minimum(abs(ends[:, None] - expected), 20)

    def quality(pair):
        a, b = pair
        overlap = (y[a, 0] & y[b, 1]).sum() / max(1, min(y[a, 0].sum(), y[b, 1].sum()))
        return merit[a, 0] + merit[b, 1] - 6 * overlap

    return max(permutations(range(len(scores)), 2), key=quality)


def texture(image):
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY).astype("f")
    raw = np.stack(
        [gray, abs(gray - cv.blur(gray, (3, 3))), abs(gray - cv.blur(gray, (9, 9)))], 2
    )
    return np.dstack([cv.blur(raw, (k, k))[::2, ::2] for k in (3, 9, 17)])


def independent(ends, masks, compact, expected):
    types = abs(ends[:2, None] - expected).argmin(1)
    return compact | masks[0, types[0]] | masks[1, types[1]]


def distance(mask):
    return cv.distanceTransform(1 - mask, cv.DIST_L2, 5)[::2, ::2]


def learn(model, span, images, rows, roi, seed):
    """Obtain approximate foreground and background labels from normal detections."""
    rng = np.random.default_rng(seed)
    samples = []
    for im, points in zip(images[::6], rows[::6], strict=True):
        _, ends, masks, compact = span_masks(span, im, points, model)
        mask = independent(ends, masks, compact, span.limits[0])
        x = texture(im)
        for label, valid in enumerate(
            [roi & (distance(mask) > 10), mask[::2, ::2] > 0]
        ):
            z = x[valid]
            if not len(z):
                return None
            samples.append(
                np.column_stack(
                    [z[rng.integers(len(z), size=384)], np.full(384, label, "f")]
                )
            )
    return fit_samples(samples, seed)


def fit_samples(samples, seed):
    x = torch.from_numpy(np.vstack(samples))
    mu = x[:, :-1].mean(0)
    std = x[:, :-1].std(0).clip(min=1e-5)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = nn.Sequential(
            nn.Linear(9, 24), nn.SiLU(), nn.Linear(24, 12), nn.SiLU(), nn.Linear(12, 1)
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.01)
        for _ in range(400):
            b = x[torch.randint(len(x), (512,))]
            loss = nn.functional.binary_cross_entropy_with_logits(
                net((b[:, :-1] - mu) / std).flatten(), b[:, -1]
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net.eval(), mu, std


@torch.no_grad()
def residual(model, x, roi, mask):
    net, mu, std = model
    dist = distance(mask)
    valid = roi & (dist > 0)
    score = np.zeros(roi.shape, "f")
    score[valid] = (
        net((torch.from_numpy(x[valid]) - mu) / std).flatten().sigmoid().numpy()
    )
    active = np.uint8((score > 0.95) & (dist > 10))
    _, labels, stats, _ = cv.connectedComponentsWithStats(active)
    if len(stats) < 2:
        return 0, active > 0
    j = 1 + stats[1:, 4].argmax()
    return stats[j, 4], labels == j


def duplicate(mask, pair, ends, masks, limits):
    """Include the matched counterpart when a spare candidate explains the residue."""
    expected, tol = limits[:2]
    for j, end in enumerate(ends):
        if j in pair:
            continue
        k = abs(expected - end).argmin()
        if (
            abs(end - expected[k]) <= tol
            and (mask & masks[j, k, ::2, ::2]).sum() > 0.5 * mask.sum()
        ):
            return masks[pair[k], k] > 0
    return None


def measure(model, span, net, roi, im, points):
    scores, ends, masks, compact = span_masks(span, im, points, model)
    expected, tol = span.limits[:2]
    x = texture(im)
    base = independent(ends, masks, compact, expected)
    direct = residual(net, x, roi, base)
    a, b = assign(scores, ends, masks, expected)
    if abs(ends[[a, b]] - expected).max() > tol:
        return direct, (0, None), None
    joint = residual(net, x, roi, compact | masks[a, 0] | masks[b, 1])
    other = duplicate(joint[1], (a, b), ends, masks, span.limits) if joint[0] else None
    return direct, joint, other


def evaluate(
    model, span, images, groups, prior, truth, seed, *, available=None, capture=None
):
    train, val, test = images
    t, v, p = groups
    result = {name: list(prior) for name in METHODS}
    roi = cv.erode(model.boundary.astype("B"), np.ones((23, 23), "B"))[::2, ::2] > 0
    net = learn(model, span, train, t, roi, seed)
    if net is None:
        return result
    limits = np.max(
        [
            [a[0], b[0]]
            for im, row in zip(val, v, strict=True)
            for a, b, _ in [measure(model, span, net, roi, im, row)]
        ],
        axis=0,
    )
    if capture is not None:
        capture[seed] = net, roi, limits[0], p
    for i, (im, points, row, target) in enumerate(
        zip(test, p, prior, truth, strict=True)
    ):
        if row[2]:
            continue
        direct, joint, other = measure(model, span, net, roi, im, points)

        for key, pred in outlines(im.shape[:2], limits, direct, joint, other).items():
            result[key][i] = (*row[:2], pred.sum(), row[3], (pred & target).sum())
    if available is not None:
        from .site_available_space import compare

        available[seed] = compare(
            model, span, net, images, groups, result["duplicate"], truth
        )
    return result


def outlines(shape, limits, direct, joint, other):
    def resize(mask):
        return (
            cv.resize(mask.astype("B"), shape[::-1], interpolation=cv.INTER_NEAREST) > 0
        )

    result = {}
    if direct[0] > limits[0]:
        result["independent"] = resize(direct[1])
    if joint[0] > limits[1]:
        mask = joint[1]
        result["joint"] = resize(mask)
        result["closed"] = resize(
            cv.morphologyEx(mask.astype("B"), cv.MORPH_CLOSE, np.ones((7, 7), "B"))
        )
        result["convex"] = resize(hull(mask))
        result["duplicate"] = (
            result["joint"] if other is None else result["convex"] | other
        )
    return result


def extend(root, previous, models, *, available=None, capture=None):
    from localization_metrics import load_mask

    from .data import load_normals, read
    from .site_partial_component import candidates

    result = {
        seed: dict.fromkeys(METHODS, rows["expanded"])
        for seed, rows in previous.items()
    }
    if not models:
        return result
    paths = sorted(root.glob("test/*/*.png"))
    test = np.stack([read(p) for p in paths])
    images = (
        load_normals(root / "train/good"),
        load_normals(root / "validation/good"),
        test,
    )
    truth = [
        load_mask(root, p.parent.name, p, im.shape[:2])
        if p.parent.name != "good"
        else np.zeros(im.shape[:2], bool)
        for p, im in zip(paths, test, strict=True)
    ]
    for seed, (model, span) in models.items():
        groups = [candidates(model, ims)[0] for ims in images]
        result[seed] = evaluate(
            model,
            span,
            images,
            groups,
            previous[seed]["expanded"],
            truth,
            seed,
            available=available,
            capture=capture,
        )
    return result
