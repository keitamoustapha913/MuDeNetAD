"""Learn to combine direct color and neural patch discrepancies on simulated damage."""

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .data import read
from .shared_dense_covariance import codes
from .shared_dense_damage import roughen
from .shared_dense_neighbors import pool, search
from .shared_dense_scale import frame, main, test_examples
from .shared_dense_transfer import metrics


def practice(image, rng):
    canvas = frame(image, 320)
    h, w = canvas.shape[:2]
    truth = np.zeros((h, w), "f")
    for _ in range(6):
        side = int(rng.integers(40, min(112, h, w) + 1))
        i, j = rng.integers([0, 0], [h - side + 1, w - side + 1])
        area = np.s_[i : i + side, j : j + side]
        patch, mask = roughen(canvas[area], rng)
        canvas[area] = patch
        truth[area] = np.maximum(truth[area], mask)
    return canvas, cv.blur(truth, (5, 5))[::4, ::4]


def prepare(root, net, seed, train):
    rng = np.random.default_rng(seed + 345)
    paths = sorted(root.glob("train/good/*.png"))[96:192]
    edited, masks = zip(*(practice(read(p), rng) for p in paths), strict=True)
    valid = [read(p) for p in sorted(root.glob("validation/good/*.png"))]
    test, truth = test_examples(root)
    features = [
        tuple(pool(x) for x in codes(net, im))
        for im in [*train, *edited, *valid, *test]
    ]
    signals = []
    for group in zip(*features, strict=True):
        signals.extend(
            np.stack(v) for v in zip(*search(group, len(train)), strict=True)
        )
    return np.stack(signals, axis=1), np.stack(masks), len(valid), truth


def fit(values, masks, seed, steps=160):
    """Fit on simulated photos only. Keep the remaining photos out of normalization."""
    x = torch.from_numpy(values[: len(masks)])
    target = torch.from_numpy(masks)
    scale = (
        x[: len(masks)].square().mean((0, 2, 3), keepdim=True).sqrt().clamp_min(1e-6)
    )
    x = torch.log1p(x / scale)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = nn.Sequential(
            nn.Conv2d(x.shape[1], 12, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(12, 8, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(8, 1, 1),
        )
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.008)
        loss = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(12.0))
        for _ in range(steps):
            idx = torch.randint(len(target), (6,))
            err = loss(model(x[idx])[:, 0], target[idx])
            optimizer.zero_grad()
            err.backward()
            optimizer.step()
    return model.eval(), scale


@torch.no_grad()
def predict(state, values):
    model, scale = state
    x = torch.log1p(torch.from_numpy(values) / scale)
    return torch.cat(
        [nn.functional.softplus(model(batch)[:, 0]) for batch in x.split(16)]
    ).numpy()


def learn(values, masks, seed, steps=160):
    return predict(fit(values, masks, seed, steps), values)


def score(root, seed, values, masks, nvalid, truth):
    end = len(masks)
    split = end * 5 // 6
    val = slice(end, end + nvalid)

    def report(method, field):
        half = float(field[val].max()) / 2
        for name, part, actual in [
            ("practice", slice(split, end), masks[split:] >= 0.5),
            ("real", slice(val.stop, None), truth),
        ]:
            yield f"{root.name} {seed} {method} {name} {metrics(field[part] - half, actual, half)}"

    color, neural = values[:, 1], values[:, 4]
    yield from report("color", color)
    yield from report("neural", neural)
    yield from report(
        "average",
        color / max(color[val].max(), 1e-6) + neural / max(neural[val].max(), 1e-6),
    )
    for method, sel in [
        ("color_net", slice(0, 3)),
        ("neural_net", slice(3, 6)),
        ("joint", slice(0, 6)),
    ]:
        field = learn(values[:, sel], masks[:split], seed)
        yield from report(method, field)


def evaluate(root, net, seed, train):
    yield from score(root, seed, *prepare(root, net, seed, train))


if __name__ == "__main__":
    main(evaluate)
