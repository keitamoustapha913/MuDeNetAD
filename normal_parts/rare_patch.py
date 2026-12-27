"""Learn shared pixel evidence from combinations rarely observed on healthy surfaces."""

import cv2 as cv
import numpy as np
import torch
from scipy.ndimage import distance_transform_edt
from torch import nn


def indices(image):
    small = cv.resize(
        image, None, fx=0.25, fy=0.25, interpolation=cv.INTER_AREA
    ).astype("f")
    b, g, r = cv.split(small)
    gray = (b + g + r) / 3
    h, w = g.shape
    y, x = np.mgrid[:h, :w].astype("f")

    def key(a, b, c):
        i, j, k = [np.clip(v, 0, 47).astype("i") for v in (a, b, c)]
        return (i * 48 + j) * 48 + k

    def log(v):
        return np.log1p(v) * 9

    light = gray / 5.34
    bg = (b - g) / 1.5 + 24
    rg = (r - g) / 1.5 + 24
    rough = cv.resize(
        cv.absdiff(
            cv.cvtColor(image, cv.COLOR_BGR2GRAY),
            cv.GaussianBlur(cv.cvtColor(image, cv.COLOR_BGR2GRAY), (5, 5), 1),
        ),
        (w, h),
        interpolation=cv.INTER_AREA,
    ).astype("f")
    detail = log(rough)
    loc = (x / w * 32, y / h * 32)
    out = [key(light, bg, rg), key(*loc, light), key(*loc, detail), key(detail, bg, rg)]
    for n in (3, 9):

        def avg(v, n=n):
            return cv.blur(v, (n, n))

        mu = avg(gray)
        spread = log(np.sqrt(np.maximum(0, avg(gray * gray) - mu * mu)))
        texture = log(avg(rough))
        out.extend(
            [
                key(mu / 5.34, avg(bg), avg(rg)),
                key(mu / 5.34, spread, texture),
                key(*loc, spread),
                key(texture, avg(bg), avg(rg)),
            ]
        )
    return np.stack(out)


def tables(images):
    counts = None
    for im in images:
        ids = indices(im)
        if counts is None:
            counts = np.zeros((len(ids), 48**3), "i")
        for c, i in zip(counts, ids, strict=True):
            c += np.bincount(i.ravel(), minlength=c.size)
    out = []
    for c in counts:
        hits = c.reshape(48, 48, 48)
        distance = distance_transform_edt(hits < 3).ravel()
        rarity = np.maximum(0, 1 - np.log1p(c) / np.log(100))
        out.append(np.stack([np.log1p(distance), rarity], 1))
    return np.array(out, "f")


def features(table, image):
    ids = indices(image)
    return (
        table[np.arange(len(ids))[:, None, None], ids]
        .transpose(1, 2, 0, 3)
        .reshape(*ids.shape[1:], -1)
    )


def edit(image, donor, rng):
    h, w = image.shape[:2]
    x, y = rng.integers([0, 0], [w, h])
    axes = tuple(map(int, rng.integers([12, 6], [82, 61])))
    angle = float(rng.uniform(0, 180))
    mask = np.zeros((h, w), "uint8")
    cv.ellipse(mask, (int(x), int(y)), axes, angle, 0, 360, 1, -1)
    if rng.random() < 0.35:
        cv.ellipse(
            mask, (int(x), int(y)), (axes[0] // 2, axes[1] // 2), angle, 0, 360, 0, -1
        )
    source = cv.resize(donor, (w, h))
    source = np.roll(source, tuple(rng.integers(0, 300, 2)), (0, 1))
    if rng.random() < 0.35:
        source = np.clip(image.astype("f") + rng.uniform(-45, 45, (1, 1, 3)), 0, 255)
    alpha = cv.GaussianBlur(
        mask.astype("f"), (7, 7), rng.uniform(0.4, 2)
    ) * rng.uniform(0.6, 1)
    edited = np.uint8(np.rint(image + (source.astype("f") - image) * alpha[:, :, None]))
    return edited, mask, (x, y)


def samples(banks, refs):
    rng = np.random.default_rng(42)
    crops = []
    targets = []
    for j, (images, table) in enumerate(zip(banks, refs, strict=True)):
        for i in range(160):
            im = images[i % len(images)]
            donor = banks[(j + rng.integers(1, len(banks))) % len(banks)]
            modified, mask, (x, y) = edit(im, donor[rng.integers(len(donor))], rng)
            view = features(table, modified)
            h, w = view.shape[:2]
            label = cv.resize(mask.astype("f"), (w, h), interpolation=cv.INTER_AREA)
            u, v = np.clip(
                np.int32([x / 4, y / 4]) + rng.integers(-32, -7, 2), 0, [w - 40, h - 40]
            )
            crops.append(view[v : v + 40, u : u + 40])
            targets.append(label[v : v + 40, u : u + 40])
    return torch.from_numpy(np.stack(crops)).permute(0, 3, 1, 2), torch.from_numpy(
        np.stack(targets)
    )


def fit(data, seed, steps=450):
    x, y = data
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        net = nn.Sequential(
            nn.Conv2d(x.shape[1], 16, 1),
            nn.SiLU(),
            nn.Conv2d(16, 16, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(16, 12, 3, padding=2, dilation=2),
            nn.SiLU(),
            nn.Conv2d(12, 1, 1),
        ).to(memory_format=torch.channels_last)
        optim = torch.optim.AdamW(net.parameters(), lr=0.004)
        for _ in range(steps):
            ids = torch.randint(len(x), (12,))
            output = net(x[ids])[:, 0]
            loss = nn.functional.binary_cross_entropy_with_logits(
                output, y[ids], pos_weight=torch.tensor(3.0)
            )
            optim.zero_grad()
            loss.backward()
            optim.step()
    return net.eval()


@torch.no_grad()
def maps(models, table, image):
    f = features(table, image)
    x = torch.from_numpy(f).permute(2, 0, 1)[None]
    return [f[:, :, ::2].mean(2)] + [net(x)[0, 0].numpy() for net in models]


def peaks(field):
    return float(cv.blur(field, (3, 3)).max())


def outline(field, threshold, shape):
    peak = cv.blur(field, (3, 3))
    if peak.max() <= threshold:
        return np.zeros(shape, bool)
    support = field > threshold * 0.45
    _, labels = cv.connectedComponents(support.astype("uint8"))
    active = np.unique(labels[peak > threshold])
    mask = np.isin(labels, active[active > 0])
    return cv.resize(mask.astype("f"), shape[::-1], interpolation=cv.INTER_LINEAR) > 0.5
