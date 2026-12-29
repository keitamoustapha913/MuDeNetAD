"""Reconstruct missing boundaries from other boundaries in the same layout."""

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .site_stable_cells import interfaces, mark_edges

METHODS = ("exchange_extent", "median_divider", "divider_context")
RADIUS = 16


def regions(cells, shape, side):
    for axis, span, k in interfaces(cells):
        height, width = shape[::-1] if axis else shape
        mid = int(np.clip(round(k * width / side), RADIUS, width - RADIUS - 1))
        start = round(span.start * height / side)
        stop = round(span.stop * height / side)
        yield axis, slice(start, stop), slice(mid - RADIUS, mid + RADIUS + 1)


def raw_profiles(image, regions):
    gray = image.min(2)
    result = []
    for axis, y, x in regions:
        strip = (gray.T if axis else gray)[y, x]
        result.append([np.median(part, 0) for part in np.array_split(strip, 4)])
    return np.asarray(result, "f")


def normalize(data):
    return (data - data.min(-1, keepdims=True)) / np.maximum(
        np.ptp(data, axis=-1, keepdims=True), 1
    )


def profiles(image, regions):
    return normalize(raw_profiles(image, regions))


def fit(training, seed):
    data = torch.from_numpy(training)
    width = data[0].numel()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = nn.Sequential(
            nn.Flatten(), nn.Linear(width, 64), nn.SiLU(), nn.Linear(64, width)
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.003)
        for _ in range(350):
            x = data[torch.randint(len(data), (32,))]
            hidden = torch.rand(x.shape[:2]) < 0.2
            hidden[:, torch.randint(x.size(1), ())] = True
            out = net(x.masked_fill(hidden[:, :, None, None], 0)).view_as(x)
            loss = (out[hidden] - x[hidden]).square().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net.eval()


@torch.no_grad()
def predict(net, data, weak):
    x = torch.from_numpy(data.copy())
    x[weak] = 0
    return net(x[None]).view_as(x).numpy()


def outline(shape, regions, weak, data):
    mask = np.zeros(shape, bool)
    for j in np.flatnonzero(weak):
        axis, y, x = regions[j]
        view = (mask.T if axis else mask)[y, x]
        field = cv.resize(data[j], view.shape[::-1], interpolation=cv.INTER_LINEAR)
        view[:] |= field > field.max(1, keepdims=True) * 0.4
    return mask


def missing(cells, mask):
    weak = np.array(
        [
            (mask.T if axis else mask)[span, k - 1 : k + 1].all()
            for axis, span, k in interfaces(cells)
        ],
        bool,
    )
    if weak.any() and np.array_equal(
        mark_edges(mask[None], cells, weak[None])[0], mask
    ):
        return weak
    return None


def probe(net, training, validation):
    """Hide each healthy edge in turn and measure profile reconstruction error."""
    median = np.median(training, axis=0)
    errors = []
    for j in range(validation.shape[1]):
        masked = validation.copy()
        masked[:, j] = 0
        with torch.no_grad():
            pred = net(torch.from_numpy(masked)).reshape(validation.shape).numpy()[:, j]
        truth = validation[:, j]
        errors.append(
            [
                np.mean((estimate - truth) ** 2)
                for estimate in (median[j], np.roll(pred, 1, axis=0), pred)
            ]
        )
    return np.mean(errors, axis=0)


def extend(root, previous, layouts):
    from localization_metrics import load_mask

    from .data import load_normals, read

    result = {
        seed: {key: list(v[METHODS[0]]) for key in METHODS}
        for seed, v in previous.items()
    }
    if not layouts:
        return result
    train = load_normals(root / "train/good")
    paths = sorted(root.glob("test/*/*.png"))
    shape = train.shape[1:3]
    for seed, (cells, masks) in layouts.items():
        edges = list(regions(cells, shape, masks.shape[-1]))
        if not edges:
            continue
        training = np.stack([profiles(im, edges) for im in train])
        median = np.median(training, axis=0)
        net = fit(training, seed)
        for i, (path, mask) in enumerate(zip(paths, masks, strict=True)):
            weak = missing(cells, mask)
            if weak is None:
                continue
            row = result[seed][METHODS[0]][i]
            coarse = cv.resize(
                mask.astype("B"), shape[::-1], interpolation=cv.INTER_NEAREST
            )
            if coarse.sum() != row[2]:
                continue
            reconstruction = predict(net, profiles(read(path), edges), weak)
            options = [outline(shape, edges, weak, v) for v in (median, reconstruction)]
            target = (
                np.zeros(shape, bool)
                if row[0]
                else load_mask(root, path.parent.name, path, shape)
            )
            for key, region in zip(METHODS[1:], options, strict=True):
                result[seed][key][i] = (
                    *row[:2],
                    region.sum(),
                    row[3],
                    (region & target).sum(),
                )
    return result
