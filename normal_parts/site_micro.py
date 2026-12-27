"""Learn small surface changes from the normal global and regional colour palettes."""

import cv2 as cv
import numpy as np
import torch
from scipy.ndimage import distance_transform_edt
from torch import nn

SIDE = 160


def reduce_image(im):
    return cv.resize(im, (SIDE, SIDE), interpolation=cv.INTER_AREA)


def codes(im, bins):
    b, g, r = cv.split(im)
    return (b.astype("i") // (256 // bins) * bins + g // (256 // bins)) * bins + r // (
        256 // bins
    )


def regions():
    y, x = np.indices((SIDE, SIDE), dtype="i")
    return y // 20 * 8 + x // 20


def lookup(train):
    global_hist = np.zeros(64**3, np.int64)
    local_hist = np.zeros(64 * 32**3, np.int64)
    offset = regions() * 32**3
    for im in train:
        np.add.at(global_hist, codes(im, 64), 1)
        np.add.at(local_hist, codes(im, 32) + offset, 1)

    def table(hist):
        return (
            np.stack([distance_transform_edt(hist == 0), np.log1p(hist)], -1)
            .reshape(-1, 2)
            .astype("f")
        )

    return table(global_hist.reshape(64, 64, 64)), np.concatenate(
        [table(row.reshape(32, 32, 32)) for row in local_hist.reshape(64, -1)]
    )


def evidence(tables, im):
    global_table, local_table = tables
    return np.concatenate(
        [global_table[codes(im, 64)], local_table[codes(im, 32) + regions() * 32**3]],
        axis=-1,
    )


def examples(tables, photos, seed=191):
    rng = np.random.default_rng(seed)
    xs = []
    ys = []
    y, x = np.indices((24, 24))
    for im in photos:
        for j in range(4):
            i, k = rng.integers(0, SIDE - 24 + 1, 2)
            patch = im.copy()
            crop = patch[i : i + 24, k : k + 24]
            cy, cx = rng.integers(6, 18, 2)
            a, b = rng.uniform(1, 5, 2)
            mask = ((x - cx) / a) ** 2 + ((y - cy) / b) ** 2 <= 1
            if j == 0:
                mask[:] = False
            elif j == 1:
                crop[mask] = np.clip(
                    crop[mask].astype("f") + rng.uniform(-100, 100), 0, 255
                )
            else:
                alpha = rng.uniform(0.25, 1)
                crop[mask] = (1 - alpha) * crop[mask] + alpha * rng.uniform(0, 255, 3)
            xs.append(evidence(tables, patch)[i : i + 24, k : k + 24].copy())
            ys.append(mask)
    return torch.from_numpy(np.stack(xs)).permute(0, 3, 1, 2), torch.tensor(
        np.stack(ys), dtype=torch.float32
    )


def fit(sets, seed, steps=400):
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        model = nn.Sequential(
            nn.Conv2d(4, 12, 1),
            nn.SiLU(),
            nn.Conv2d(12, 12, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(12, 1, 3, padding=1),
        )
        opt = torch.optim.AdamW(model.parameters(), lr=0.004)
        for step in range(steps):
            x, y = sets[step % len(sets)]
            idx = torch.randint(len(x), (24,))
            z = model(x[idx])[:, 0]
            target = y[idx]
            p = z.sigmoid()
            dice = (2 * (p * target).sum((1, 2)) + 1) / ((p + target).sum((1, 2)) + 1)
            loss = (
                1
                - dice.mean()
                + nn.functional.binary_cross_entropy_with_logits(z, target)
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model.eval()


@torch.no_grad()
def fields(tables, photos, nets):
    x = torch.from_numpy(np.stack([evidence(tables, im) for im in photos])).permute(
        0, 3, 1, 2
    )
    result = {"global": x[:, 0].numpy(), "local": x[:, 2].numpy()}
    for name, net in nets.items():
        result[name] = torch.cat(
            [nn.functional.softplus(net(b)[:, 0]) for b in x.split(8)]
        ).numpy()
    return result


def training_set(images):
    """Build a normal palette and independent synthetic examples for one collection."""
    train = [reduce_image(im) for im in images]
    if len(train) <= 96:
        raise ValueError("Need reference photos and 96 additional normal examples")
    tables = lookup(train[:-96])
    return tables, examples(tables, train[-96:])


def inspect(
    prior, net, tables, validation, images, *, index=1, ratio=0.25, confirm=True
):
    """Keep earlier outlines, supplement blank masks after normal calibration."""
    from .site_fine import strength, supplement

    controls = [reduce_image(im) for im in validation]
    photos = controls + [reduce_image(im) for im in images]
    maps = fields(tables, photos, {"net": net})
    n = len(controls)
    prior = list(prior)
    candidates = supplement(prior, maps["net"], n, index, ratio)
    if not confirm:
        yield from candidates
        return
    if n < 2:
        raise ValueError("Insufficient validation photos")
    scores = strength(maps["global"])[:, index]
    flags = scores[n:] > scores[:n].max()
    for mask, new, flag in zip(prior, candidates, flags, strict=True):
        yield new if flag else mask
