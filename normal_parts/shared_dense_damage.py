"""Learn dense damage maps on generic crops without target-product training."""

import cv2 as cv
import numpy as np

from .shared_surface_shading import train


def roughen(crop, rng, mode="mixed"):
    """Displace an irregular piece of the surface and change its reflectance."""
    h, w = crop.shape[:2]
    canvas = np.zeros((h, w), "B")
    if rng.random() < 0.2:
        return crop, canvas.astype("f")
    steps = rng.integers(3, 10)
    path = np.cumsum(rng.normal(size=(steps, 2)), 0)
    path -= path.mean(0)
    path /= max(1, np.linalg.norm(path, axis=1).max())
    path *= rng.uniform(6, 27)
    path += rng.uniform(0.2, 0.8, 2) * [w, h]
    cv.polylines(
        canvas, [np.rint(path).astype("i")], False, 1, int(rng.integers(1, 14))
    )
    mask = canvas.astype("f")
    alpha = cv.GaussianBlur(mask, (7, 7), rng.uniform(0.3, 1.5))
    source = np.roll(crop.astype("f"), rng.integers(-5, 6, 2), axis=(0, 1))
    side = np.gradient(alpha, axis=int(rng.integers(2)))
    gain = rng.uniform(0.25, 0.85) if rng.random() < 0.8 else rng.uniform(1.15, 1.8)
    changed = source * (gain + side[:, :, None] * rng.uniform(-1, 1)) + rng.normal(
        0, 8, 3
    )
    changed += rng.normal(0, rng.uniform(0, 10), (h, w, 1))
    return np.clip(crop + (changed - crop) * alpha[:, :, None], 0, 255).astype(
        "B"
    ), mask


def sample_crops(images, seed):
    rng = np.random.default_rng(seed)
    crops = []
    for im in images:
        h, w = im.shape[:2]
        for _ in range(4):
            side = int(rng.uniform(0.15, 0.4) * min(h, w))
            i, j = rng.integers([0, 0], [h - side + 1, w - side + 1])
            crops.append(
                cv.resize(
                    im[i : i + side, j : j + side],
                    (80, 80),
                    interpolation=cv.INTER_AREA,
                )
            )
    return crops


def fit(crops, seed):
    return train(crops, seed, steps=500, simulate=roughen)


def adapt(model, crops, seed, steps=160):
    """Continue supervised synthetic edit training on healthy examples from the target."""
    from copy import deepcopy

    import torch

    from .shared_surface_shading import inputs

    rng = np.random.default_rng(seed + 100)
    net = deepcopy(model).train()
    opt = torch.optim.AdamW(net.parameters(), lr=0.001)
    for step in range(steps):
        images, labels = zip(
            *(
                roughen(np.rot90(crops[i], step % 4), rng)
                for i in rng.integers(len(crops), size=10)
            ),
            strict=True,
        )
        logits = net(inputs(images))[:, 0]
        target = torch.tensor(np.stack(labels)[:, ::2, ::2])
        loss = torch.nn.functional.binary_cross_entropy_with_logits(
            logits, target, pos_weight=torch.tensor(5.0)
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()
