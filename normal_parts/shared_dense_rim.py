"""Learn outer boundaries from edges repeated around healthy openings."""

import numpy as np
import torch

from .shared_aperture import features, opening, outline, train


def evidence(image, hole):
    f, _ = features(image, hole.center, int(np.ceil(5 * hole.radius)))
    # A consistently bright-to-dark transition around the opening suggests
    # the outer boundary, even when individual rays cross reflections.
    edge = f[:, :, 9] - f[:, :, 11]
    return f, edge


def examples(image, hole):
    f, edge = evidence(image, hole)
    r = np.arange(len(f))[:, None]
    allowed = (r > hole.radius + 3) & (r < 3 * hole.radius)
    peak = np.where(allowed, edge.mean(1, keepdims=True), -np.inf).argmax()
    # Allow local variations around the consensus edge.
    outer = (edge * np.exp(-0.5 * ((r - peak) / 3) ** 2)).argmax(0)
    use = (r > hole.radius + 2) & (r < 3 * hole.radius) & (abs(outer - peak) < 6)
    return f[use][::8], (abs(r - outer) <= 1)[use][::8]


def learn(images, holes, seed):
    rows = [
        examples(im, h) for im, h in zip(images, holes, strict=True) if h is not None
    ]
    return train(rows, seed)


@torch.no_grad()
def options(image, hole, net):
    f, edge = evidence(image, hole)
    prob = net(torch.tensor(f)).sigmoid().numpy()[:, :, 0]
    for name, value in [
        ("edge", edge.clip(0)),
        ("network", prob),
        ("joint", prob * edge.clip(0)),
    ]:
        yield name, outline(hole, value, image.shape[:2])


def threshold(holes):
    sizes = [h.radius for h in holes if h is not None]
    return max(sizes) + 1 if sizes else np.inf


def compare(train, valid, region, images, prior, seed):
    holes = [opening(im, region) for im in train]
    limit = threshold(holes + [opening(im, region) for im in valid])
    out = {name: list(prior) for name in ("connected", "edge", "network", "joint")}
    changes = []
    if not any(holes):
        return out, limit, changes
    net = learn(train, holes, seed)
    for i, (image, _) in enumerate(zip(images, prior, strict=True)):
        hole = opening(image, region)
        if hole is None or hole.radius <= limit:
            continue
        changes.append(i)
        for name, mask in options(image, hole, net):
            out[name][i] = mask
    return out, limit, changes
