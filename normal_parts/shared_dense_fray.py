"""Learn exposed material from the natural boundaries of healthy products."""

import lzma
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .data import read
from .shared_dense_archive import write_masks
from .shared_dense_silhouette_report import report
from .shared_palette_refine_report import load_prior, unpack
from .shared_rimloss import Footprint, background, distance


def features(im):
    b, g, r = cv.split(im.astype("f"))
    gray = cv.cvtColor(im, cv.COLOR_BGR2GRAY).astype("f")
    a = [gray / 100, (r - b) / 20, (g - (r + b) / 2) / 10]
    detail = abs(gray - cv.GaussianBlur(gray, (5, 5), 1))
    for size in (3, 7, 15):
        k = (size, size)
        a.extend(
            [
                cv.blur(detail, k) / 5,
                cv.blur(a[1], k),
                cv.blur(a[2], k),
                np.sqrt(np.maximum(0, cv.blur(gray**2, k) - cv.blur(gray, k) ** 2))
                / 25,
            ]
        )
    return np.stack(a, -1)


def trainset(train, fp):
    rng = np.random.default_rng(42)
    rows = []
    for im in train:
        bg = background(im, fp.center, fp.radius)
        d = distance(~bg)
        f = features(im)
        rows.append(
            np.stack([rng.choice(f[a], 512) for a in [(d > 15), (d > 0) & (d <= 4)]])
        )
    return np.concatenate(rows, axis=1)


@torch.random.fork_rng(devices=[])
def fit(rows, seed):
    torch.manual_seed(seed)
    x = torch.tensor(rows.reshape(-1, rows.shape[-1]))
    y = torch.arange(len(x)) >= len(x) // 2
    net = nn.Sequential(
        nn.Linear(x.size(-1), 32),
        nn.SiLU(),
        nn.Linear(32, 16),
        nn.SiLU(),
        nn.Linear(16, 1),
    )
    opt = torch.optim.Adam(net.parameters(), lr=0.005)
    for _ in range(500):
        ids = torch.randint(len(x), (512,))
        loss = nn.functional.binary_cross_entropy_with_logits(
            net(x[ids])[:, 0], y[ids].float()
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net


def grow(old, bg, depth, score, threshold, margin):
    candidate = (score > threshold) & (depth > margin) & ~bg
    joined = cv.morphologyEx(
        candidate.astype("B"), cv.MORPH_CLOSE, np.ones((5, 5), "B")
    )
    labels = cv.connectedComponents(joined)[1]
    ids = np.unique(labels[old])
    return old | ((labels > 0) & np.isin(labels, ids))


@torch.no_grad()
def predict(net, im):
    return net(torch.tensor(features(im))).sigmoid().numpy()[:, :, 0]


def evaluate(root, archives, save_to=None):
    train = list(map(read, sorted(root.glob("train/good/*.png"))[:96]))
    valid = list(map(read, sorted(root.glob("validation/good/*.png"))))
    fp = Footprint.learn(train, valid)
    if fp is None:
        raise ValueError("No stable foreground")
    rows = trainset(train, fp)
    test = sorted(root.glob("test/*/*.png"))
    margin = 3 * fp.limit
    yield f"{root.name} margin {margin} radius {fp.radius}"
    for seed, source in archives:
        net = fit(rows, seed)
        archive = load_prior(source)
        prior = [
            unpack(
                archive[root.name, seed, p.relative_to(root).as_posix()], fp.depth.shape
            )
            for p in test
        ]
        names = ["all_edges", "interior", "mixed75", "mixed90", "mixed98"]
        outputs = {key: list(prior) for key in names}
        for i, old in enumerate(prior):
            if not old.any():
                continue
            im = read(test[i])
            bg = background(im, fp.center, fp.radius)
            fraction = bg[old].mean()
            if fraction < 0.25:
                continue
            score = predict(net, im)
            outputs["all_edges"][i] = grow(old, bg, fp.depth, score, 0.9, 0)
            outputs["interior"][i] = grow(old, bg, fp.depth, score, 0.9, margin)
            if fraction <= 0.6:
                for cut in (75, 90, 98):
                    outputs[f"mixed{cut}"][i] = grow(
                        old, bg, fp.depth, score, cut / 100, margin
                    )
                yield f"{root.name} {seed} {test[i].relative_to(root)} fraction {fraction:.4f} added {(outputs['mixed90'][i] & ~old).sum()}"
        if save_to is not None:
            with lzma.open(
                save_to / f"shared_dense_fray_{seed}.txt.xz", "xt"
            ) as stream:
                write_masks(root, seed, outputs["mixed90"], stream)
        yield from report(root, seed, test, {"prior": prior, **outputs})


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    args = sys.argv[2:]
    save_to = None
    if args[:1] == ["--save-to"]:
        save_to = Path(args[1])
        args = args[2:]
    archives = [
        (int(seed), path) for seed, path in zip(args[::2], args[1::2], strict=True)
    ]
    for line in evaluate(Path(sys.argv[1]), archives, save_to):
        print(line, flush=True)
