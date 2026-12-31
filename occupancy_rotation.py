"""Learn foreground occupancy with orientation augmentation on square patches."""

import cv2 as cv
import numpy as np
import torch

from normal_parts import mobile_counts as mobile
from normal_parts import mobile_spectrum as spectrum
from vacant_area import examples, network


def validation(images, spec, discovery):
    level, modes, _ = discovery
    pairs = {}
    for i, im in enumerate(images):
        parts = list(
            spectrum.elongated(im if spec[1] == 1 else 255 - im, level, spec[3])
        )
        matches = [
            [r for r in parts if abs(r[2] - mode) < spec[3] / 2] for mode in modes
        ]
        if all(len(group) == 1 for group in matches):
            pairs[i] = [group[0] for group in matches]
    return list(examples(images, spec, (level, modes, pairs)))


@torch.random.fork_rng(devices=[])
def fit(rows, seed, steps=300):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    turns = np.random.default_rng(seed + 1)
    model = network()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    images, targets = map(np.stack, zip(*rows, strict=True))
    positives = np.column_stack(np.where(targets))
    n, h, w = images.shape
    for _ in range(steps):
        b, y, x = positives[rng.integers(len(positives), size=10)].T.copy()
        b[:5] = rng.integers(n, size=5)
        y[:5] = rng.integers(h, size=5)
        x[:5] = rng.integers(w, size=5)
        index = (
            b[:, None, None],
            (y[:, None, None] + np.arange(-24, 24)[:, None]).clip(0, h - 1),
            (x[:, None, None] + np.arange(-24, 24)).clip(0, w - 1),
        )
        pair = np.stack([images[index], targets[index]], axis=1)
        batch = np.stack(
            [
                np.rot90(sample, k, axes=(-2, -1))
                for sample, k in zip(
                    pair, turns.integers(4, size=len(pair)), strict=True
                )
            ]
        )
        x = torch.from_numpy(batch).float()
        logits = model(x[:, :1] / 127.5 - 1)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, x[:, 1:])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return model.eval()


@torch.no_grad()
def field(net, small):
    x = torch.from_numpy(small).float()[None, None] / 127.5 - 1
    return net(x)[0, 0].sigmoid().numpy()


def calibrate(net, held):
    if not held:
        raise ValueError("No complete validation inventories")
    levels = np.arange(1, 20) / 20
    counts = np.zeros((len(levels), 3), dtype=np.int64)
    for im, target in held:
        prob = field(net, im)
        for i, t in enumerate(levels):
            pred = prob > t
            counts[i] += [
                int(target.sum()),
                int((pred & target.astype(bool)).sum()),
                int(pred.sum()),
            ]
    scores = 2 * counts[:, 1] / (counts[:, 0] + counts[:, 2])
    return float(levels[scores.argmax()]), float(scores[9]), float(scores.max())


def masks(image, support, models, levels):
    small = mobile.gray_image(image)
    out = {"support": support}
    for key, net in models.items():
        prob = cv.resize(field(net, small), support.shape[::-1])
        out[key] = support & (prob <= 0.5)
        out[key + "_fit"] = support & (prob <= levels[key][0])
    return out
