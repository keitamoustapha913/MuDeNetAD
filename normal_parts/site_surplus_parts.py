"""Verify extra compact parts and locate the overrepresented type."""

import cv2 as cv
import numpy as np
import torch

from .site_component_edits import crops


def features(patches):
    """Summarize brightness and texture in concentric bands around each candidate."""
    d = np.hypot(*np.mgrid[-26:27, -26:27])
    g = patches.mean(4)
    return np.stack(
        [
            f(g[:, :, (d >= i) & (d < i + 3)], axis=2)
            for i in range(0, 27, 3)
            for f in (np.mean, np.std)
        ],
        2,
    ).astype("f")


@torch.random.fork_rng(devices=[])
def fit(features, labels, seed):
    from torch import nn

    torch.manual_seed(seed)
    x = torch.tensor(features)
    mean = x.mean((0, 1))
    std = x.std((0, 1)).clamp_min(0.01)
    x = (x - mean) / std
    y = torch.tensor(labels).long()
    model = nn.Sequential(nn.Linear(x.shape[-1], 32), nn.SiLU(), nn.Linear(32, 3))
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    for _ in range(300):
        idx = torch.randint(len(x), (32,))
        logits = model(x[idx])
        loss = nn.functional.cross_entropy(logits.flatten(0, 1), y[idx].flatten())
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model.eval(), mean, std


@torch.no_grad()
def classify(model, x):
    net, mean, std = model
    return net((torch.tensor(x) - mean) / std).softmax(-1).numpy()


def outline(im, point, radius, ref):
    """Align the median type appearance locally before projecting its silhouette."""
    scale = radius * im.shape[1] / (256 * 25)
    center = (point[:2] + 0.5) * im.shape[1::-1] / [256, 192] - 0.5
    y, x = np.mgrid[-31:32, -31:32]
    crop = cv.remap(
        im.astype("f").mean(2),
        np.float32(center + np.stack([x, y], 2) * scale),
        None,
        cv.INTER_LINEAR,
    )
    _, _, _, (u, v) = cv.minMaxLoc(cv.matchTemplate(crop, ref, cv.TM_CCOEFF_NORMED))
    c = center + np.array([u - 5, v - 5]) * scale
    bg = np.median(ref[21:32, 21:32])
    expected = ref > bg + 0.25 * (ref.max() - bg)
    mat = np.array([[scale, 0, c[0] - 26 * scale], [0, scale, c[1] - 26 * scale]])
    return (
        cv.warpAffine(
            expected.astype("B"), mat, im.shape[1::-1], flags=cv.INTER_NEAREST
        )
        > 0
    )


def train_review(images, result, seed):
    """Use normal inventory assignments as positives and spare peaks as negatives."""
    from . import site_template_completion as template

    train, val, test = images
    if not len(train) or not len(val):
        return None
    points, limit, radius, _, _ = result
    split = template.partition(
        [
            template.features(batch, p, radius)
            for batch, p in zip(images[:2], points[:2], strict=True)
        ]
    )
    if split is None:
        return None
    expected, codes = split

    def collect(ims, pts):
        return np.stack([crops(im, p, radius) for im, p in zip(ims, pts, strict=True)])

    samples = collect(train, points[0])
    labels = np.column_stack([codes[0][:, :, 0], np.full(len(train), 2)])
    if not (0 < expected < labels.shape[1] - 1):
        return None
    model = fit(features(samples), labels, seed)
    validation = classify(model, features(collect(val, points[1])))[:, :, 2]
    # Require separation on held-out healthy bags before trusting this classifier.
    reject = validation[:, -1].min()
    if reject <= max(0.5, validation[:, :-1].max()):
        return None
    refs = [np.median(samples[labels == t].mean(3), 0).astype("f") for t in (0, 1)]

    def review(i, prior, fallback):
        pts = points[2][i]
        if pts[-1, 2] <= limit:
            return prior
        im = test[i]
        probs = classify(model, features(crops(im, pts, radius)[None]))[0]
        types = probs.argmax(1)
        if probs[-1, 2] >= reject:
            # Rejecting one peak cannot explain an independent type imbalance.
            if (types[:-1] == 2).any() or types[:-1].sum() != expected:
                return prior
            return fallback if fallback is not None else prior
        if (types == 2).any() or types.sum() not in (expected, expected + 1):
            return prior
        excess = int(types.sum() > expected)
        return np.logical_or.reduce(
            [outline(im, p, radius, refs[excess]) for p in pts[types == excess]]
        )

    return review
