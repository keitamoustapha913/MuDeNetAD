"""Estimate exposed background along the boundary of adjacent material regions."""

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .site_material_spread import participants

METHODS = ("cell_outline", "direct_exposure", "exposed_region")


def saturation(image):
    return cv.blur(cv.cvtColor(image, cv.COLOR_BGR2HSV)[:, :, 1], (7, 7))[::4, ::4]


def footprint(train, parts, mobile):
    indices = participants(parts, mobile)
    if len(indices) < 2:
        return None
    ref = np.median(train, axis=0).astype("B")
    threshold, binary = cv.threshold(ref, 0, 1, cv.THRESH_OTSU)
    regions = [
        cv.resize(
            parts[i][0].astype("B"), ref.shape[::-1], interpolation=cv.INTER_NEAREST
        )
        > 0
        for i in indices
    ]
    _, labels = cv.connectedComponents(binary)
    dominant = [np.bincount(labels[r]).argmax() for r in regions]
    if not dominant[0] or len(set(dominant)) != 1:
        return None
    return labels == dominant[0], regions, threshold


def exposed(background, support):
    _, labels = cv.connectedComponents(background.astype("B"))
    return support & (labels > 0) & np.isin(labels, np.unique(labels[~support]))


def features(image):
    color = cv.cvtColor(image, cv.COLOR_BGR2HSV).astype("f")[:, :, 1:]
    mean = cv.blur(color, (7, 7))
    deviation = cv.blur(abs(color - mean), (7, 7))
    return np.dstack([mean, deviation])[::4, ::4] / 255


def fit(train, support, seed):
    ring = cv.dilate(support.astype("B"), np.ones((11, 11), "B")) > 0
    inner = cv.erode(support.astype("B"), np.ones((7, 7), "B")) > 0
    outer = ring & ~(cv.dilate(support.astype("B"), np.ones((5, 5), "B")) > 0)
    if not inner.any() or not outer.any():
        return None
    samples = np.stack([features(im)[inner | outer] for im in train[::6]])
    data = torch.from_numpy(samples)
    inside = inner[inner | outer]
    groups = [data[:, inside].reshape(-1, 4), data[:, ~inside].reshape(-1, 4)]
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = nn.Sequential(
            nn.Linear(4, 24), nn.SiLU(), nn.Linear(24, 16), nn.SiLU(), nn.Linear(16, 1)
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.01)
        target = torch.arange(2).repeat_interleave(256).float()
        for _ in range(400):
            x = torch.cat([g[torch.randint(len(g), (256,))] for g in groups])
            loss = nn.functional.binary_cross_entropy_with_logits(
                net(x).flatten(), target
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net.eval()


@torch.no_grad()
def predict(net, image, support):
    scores = net(torch.from_numpy(features(image)))[:, :, 0].numpy()
    return exposed(scores > 0, support)


def fractions(mask, regions):
    return np.array([mask[r].mean() for r in regions])


def candidate(values, limits):
    return (values > limits).all() and (values < 0.5).all()


def extend(root, previous, targets, mixtures):
    from localization_metrics import load_mask

    from .data import load_normals, read

    result = {
        seed: {key: list(v[METHODS[0]]) for key in METHODS}
        for seed, v in previous.items()
    }
    if not mixtures:
        return result
    train = load_normals(root / "train/good")
    validation = load_normals(root / "validation/good")
    typical = np.stack([saturation(im) for im in train])
    paths = sorted(root.glob("test/*/*.png"))
    shape = train.shape[1:3]
    for seed, mix in mixtures.items():
        layout = footprint(typical, targets[seed].parts, mix.crowd.part)
        if layout is None:
            continue
        support, regions, threshold = layout
        net = fit(train, support, seed)
        if net is None:
            continue
        limits = np.max(
            [
                fractions(predict(net, im, support), regions)
                for group in (train, validation)
                for im in group
            ],
            0,
        )
        for i, path in enumerate(paths):
            row = result[seed][METHODS[0]][i]
            if not 0 < row[2] < support.sum() * 16:
                continue
            image = read(path)
            mask = predict(net, image, support)
            if not candidate(fractions(mask, regions), limits):
                continue
            direct = exposed(saturation(image) <= threshold, support)
            target = (
                np.zeros(shape, bool)
                if row[0]
                else load_mask(root, path.parent.name, path, shape)
            )
            for key, local in zip(METHODS[1:], (direct, mask), strict=True):
                out = (
                    cv.resize(
                        local.astype("B"), shape[::-1], interpolation=cv.INTER_NEAREST
                    )
                    > 0
                )
                result[seed][key][i] = (
                    *row[:2],
                    out.sum(),
                    row[3],
                    (out & target).sum(),
                )
    return result
