"""Learn narrow reflections on the exposed surface between moving items."""

import cv2 as cv
import numpy as np
import torch
from torch import nn

METHODS = ("surplus_vote", "bright_ridge", "gap_reflection")


def threshold(images, part):
    samples = np.concatenate(
        [
            cv.cvtColor(im, cv.COLOR_BGR2HSV)[::8, ::8, 1][part[::8, ::8]]
            for im in images[::6]
        ]
    )
    return cv.threshold(samples, 0, 1, cv.THRESH_OTSU)[0]


def surface(im, part, limit):
    sat = cv.cvtColor(im, cv.COLOR_BGR2HSV)[:, :, 1]
    mask = part & (sat <= limit)
    return cv.erode(mask.astype("B"), np.ones((7, 7), "B")) > 0


def features(im):
    x = cv.GaussianBlur(im.astype("f").mean(2), (3, 3), 0)
    fine = x - cv.blur(x, (5, 5))
    wide = x - cv.blur(x, (15, 15))
    ridge = cv.morphologyEx(
        x, cv.MORPH_TOPHAT, cv.getStructuringElement(cv.MORPH_ELLIPSE, (11, 11))
    )
    return np.dstack(
        [ridge, fine, wide, cv.blur(abs(fine), (9, 9)), cv.blur(ridge, (9, 9)), x / 20]
    )


def synthesize(im, rng):
    h, w = im.shape[:2]
    alpha = np.zeros((h, w), "f")
    for _ in range(24):
        center = tuple(map(int, rng.integers([w, h])))
        axes = tuple(map(int, rng.integers(10, 80, 2)))
        cv.ellipse(
            alpha,
            center,
            axes,
            float(rng.uniform(0, 180)),
            0,
            float(rng.uniform(45, 180)),
            float(rng.uniform(0.25, 1)),
            int(rng.integers(1, 5)),
        )
    alpha = cv.GaussianBlur(alpha, (5, 5), 0)
    return np.uint8(im + (255 - im) * alpha[:, :, None]), alpha > 0.15


def fit(train, part, limit, seed, *, segment=surface):
    rng = np.random.default_rng(seed)
    samples = []
    for im in train:
        region = segment(im, part, limit)
        modified, changed = synthesize(im, rng)
        if not (region & changed).any():
            continue
        groups = []
        for image, valid in [(im, region), (modified, region & changed)]:
            x = features(image)[valid]
            groups.append(
                x[rng.choice(len(x), size=512, p=(1 + x[:, 0]) / (1 + x[:, 0]).sum())]
            )
        samples.append(groups)
    if not samples:
        return None
    data = torch.from_numpy(np.stack(samples)).transpose(0, 1).reshape(2, -1, 6)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = nn.Sequential(
            nn.Linear(6, 24), nn.SiLU(), nn.Linear(24, 16), nn.SiLU(), nn.Linear(16, 1)
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.01)
        target = torch.arange(2).repeat_interleave(256).float()
        for _ in range(400):
            x = torch.cat([g[torch.randint(len(g), (256,))] for g in data])
            loss = nn.functional.binary_cross_entropy_with_logits(
                net(x).flatten(), target
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net.eval()


@torch.no_grad()
def maps(im, part, limit, radius, net):
    mask = surface(im, part, limit)
    x = features(im)[mask]
    raw = np.zeros((*mask.shape, 2), "f")
    raw[mask, 0] = x[:, 0]
    raw[mask, 1] = net(torch.from_numpy(x)).flatten().relu().numpy()
    return cv.blur(raw, (radius, radius)), mask


def outline(response, mask, limit):
    peak = response.max()
    if peak <= limit:
        return None
    return mask & (response > 0.5 * peak)


def extend(root, previous, mixtures):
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
    paths = sorted(root.glob("test/*/*.png"))
    for seed, mix in mixtures.items():
        part = mix.crowd.part
        limit = threshold(train, part)
        net = fit(train, part, limit, seed)
        if net is None:
            continue
        args = (part, limit, mix.crowd.radius, net)
        ceilings = np.max(
            [
                maps(im, *args)[0].max((0, 1))
                for group in (train, validation)
                for im in group
            ],
            0,
        )
        for i, (path, row) in enumerate(
            zip(paths, result[seed][METHODS[0]], strict=True)
        ):
            if row[2]:
                continue
            image = read(path)
            scores, mask = maps(image, *args)
            for j, key in enumerate(METHODS[1:]):
                out = outline(scores[:, :, j], mask, ceilings[j])
                if out is None:
                    continue
                hit = (
                    0
                    if row[0]
                    else (
                        out & load_mask(root, path.parent.name, path, image.shape[:2])
                    ).sum()
                )
                result[seed][key][i] = (*row[:2], out.sum(), row[3], hit)
    return result
