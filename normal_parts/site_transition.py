"""Learn local color transitions and share a synthetic damage model across collections."""

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .site_item_injury import injury


def codes(image):
    b, g, r = cv.split(cv.blur(image, (3, 3))[::2, ::2].astype("i"))
    return (((r - b + 256) // 32) * 16 + (2 * g - r - b + 512) // 64) * 8 + (
        (r + 2 * g + b) // 128
    )


def pairs(grid):
    return [(grid[:-2], grid[2:]), (grid[:, :-2], grid[:, 2:])]


def learn(train):
    bank = np.zeros((2048, 2048), "i")
    for image in train[::3]:
        for a, b in pairs(codes(image)):
            np.add.at(bank, (a, b), 1)
    return bank + bank.T


def response(image, bank):
    grid = codes(image)
    z = np.zeros(grid.shape, "f")
    for (a, b), (u, v) in zip(pairs(grid), pairs(z), strict=True):
        cost = 1 / (1 + bank[a, b].astype("f"))
        u += cost
        v += cost
    return z


def planes(z):
    return np.stack([z, cv.blur(z, (3, 3)), cv.blur(z, (7, 7)), z / max(z.max(), 1e-6)])


def images(train, bank, seed, count=480):
    rng = np.random.default_rng(seed)
    data = []
    for i in rng.integers(len(train), size=count):
        im = train[i]
        y, x = rng.integers(0, np.array(im.shape[:2]) - 95)
        edit, target = injury(im[y : y + 96, x : x + 96], rng)
        z = response(edit, bank)
        if cv.blur(z, (3, 3)).max() < 1:
            continue
        label = cv.resize(target, z.shape[::-1], interpolation=cv.INTER_AREA)
        data.append(np.concatenate([planes(z), label[None]]))
    return np.stack(data)


def convfit(data, seed):
    x = torch.from_numpy(np.concatenate(data)).contiguous(
        memory_format=torch.channels_last
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        modules = []
        for a, b, d in [(4, 12, 1), (12, 12, 2), (12, 12, 3), (12, 12, 1)]:
            modules.extend([nn.Conv2d(a, b, 3, padding=d, dilation=d), nn.SiLU()])
        net = nn.Sequential(*modules, nn.Conv2d(12, 1, 1)).to(
            memory_format=torch.channels_last
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.004)
        for _ in range(500):
            batch = x[torch.randint(len(x), (12,))]
            loss = nn.functional.binary_cross_entropy_with_logits(
                net(batch[:, :4])[:, 0], batch[:, 4]
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net.eval()


METHODS = (
    "peak_context",
    "direct_transition",
    "other_collections",
    "shared_transition",
)


def calibrate(train, val, bank):
    from itertools import chain

    levels = []
    for im in chain((im for i, im in enumerate(train) if i % 3), val):
        z = response(im, bank)
        levels.append([cv.blur(z, (k, k)).max() for k in (3, 7)])
    return np.max(levels, axis=0)


def candidate(z, limits):
    small, large = limits
    return bool(((cv.blur(z, (3, 3)) > small) & (cv.blur(z, (7, 7)) > large)).any())


@torch.no_grad()
def outline(z, shape, model=None):
    x = planes(z)
    peak = cv.resize(x[1], shape[::-1]).argmax()
    if model is None:
        score = x[1] - 0.25 * x[1].max()
    else:
        score = model(torch.from_numpy(x[None]))[0, 0].numpy()
    _, labels = cv.connectedComponents((cv.resize(score, shape[::-1]) > 0).astype("B"))
    return (labels > 0) & (labels == labels.flat[peak])


def evaluate(previous, proposals, datasets):
    result = {
        r: {
            s: {key: list(v["peak_context"]) for key in METHODS}
            for s, v in rows.items()
        }
        for r, rows in previous.items()
    }
    roots = list(previous)
    for seed, groups in datasets.items():
        shared = convfit([groups[r] for r in roots], seed)
        transfer = {}
        for (root, i), (z, target) in proposals.items():
            rows = result[root][seed]
            row = rows["peak_context"][i]
            if row[2]:
                continue
            fold = roots.index(root) % 2
            if fold not in transfer:
                transfer[fold] = convfit(
                    [groups[r] for j, r in enumerate(roots) if j % 2 != fold], seed
                )
            for key, net in zip(
                METHODS[1:], (None, transfer[fold], shared), strict=True
            ):
                mask = outline(z, target.shape, net)
                rows[key][i] = (*row[:2], mask.sum(), row[3], (mask & target).sum())
    return result


def extend(previous):
    from localization_metrics import load_mask

    from .data import load_normals, read

    datasets = {42: {}, 7: {}}
    proposals = {}
    for root, rows in previous.items():
        train = load_normals(root / "train/good")
        val = load_normals(root / "validation/good")
        bank = learn(train)
        limits = calibrate(train, val, bank)
        for seed, groups in datasets.items():
            groups[root] = images(train, bank, seed)
        paths = sorted(root.glob("test/*/*.png"))
        for i, path in enumerate(paths):
            if all(rows[s]["peak_context"][i][2] for s in datasets):
                continue
            im = read(path)
            z = response(im, bank)
            if candidate(z, limits):
                shape = im.shape[:2]
                target = (
                    np.zeros(shape, bool)
                    if path.parent.name == "good"
                    else load_mask(root, path.parent.name, path, shape)
                )
                proposals[root, i] = z, target
    return evaluate(previous, proposals, datasets)
