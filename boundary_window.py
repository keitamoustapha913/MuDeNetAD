"""Learn local outline corrections from ordered image and mask neighborhoods."""

import cv2 as cv
import numpy as np
import torch
from torch import nn

from boundary_affinity import simulate
from normal_parts.data import read


def windows(image, mask, y, x):
    frame = np.concatenate((image, mask[:, :, None].astype("B")), axis=2)
    padded = np.pad(frame, ((3, 3), (3, 3), (0, 0)), mode="edge")
    views = np.lib.stride_tricks.sliding_window_view(padded, (7, 7), axis=(0, 1))
    return views[y, x]


def normalize(batch):
    color = batch[:, :3].float()
    delta = color - color.mean((2, 3), keepdim=True)
    return torch.cat((delta / 64, batch[:, 3:].float() - 0.5), 1)


def natural(patch, rng):
    # Intersect a random color projection with a level drawn from the crop.
    axis = rng.normal(size=3)
    plane = cv.GaussianBlur(patch.astype("f") @ axis, (5, 5), 1)
    target = plane > np.quantile(plane, rng.uniform(0.25, 0.75))
    y, x = rng.integers(-2, 3, 2)
    prompt = (
        cv.warpAffine(
            target.astype("B"),
            np.float32([[1, 0, x], [0, 1, y]]),
            (64, 64),
            borderMode=cv.BORDER_REPLICATE,
        )
        > 0
    )
    return patch, prompt, target


def examples(roots, seed, mixed):
    rng = np.random.default_rng(seed)
    jitter = np.random.default_rng(seed + 100)
    inputs, labels = [], []
    for root in roots:
        paths = sorted((root / "train/good").glob("*.png"))
        for i in rng.permutation(len(paths))[:48]:
            image = read(paths[i])
            for j in range(10):
                top, left = [rng.integers(s - 63) for s in image.shape[:2]]
                patch = image[top : top + 64, left : left + 64]
                im, mask, target = simulate(patch, rng)
                if mixed and j % 2:
                    im, mask, target = natural(patch, jitter)
                yy, xx = np.nonzero(edge(mask))
                # Separate sampling stream keeps source photos and crops paired.
                draw = rng.random(64)
                if not len(yy):
                    continue
                ids = (draw * len(yy)).astype(int)
                y, x = yy[ids], xx[ids]
                inputs.append(windows(im, mask, y, x))
                labels.append(target[y, x])
    return torch.from_numpy(np.concatenate(inputs)), torch.from_numpy(
        np.concatenate(labels)
    ).float()


def edge(mask):
    return (
        cv.morphologyEx(mask.astype("B"), cv.MORPH_GRADIENT, np.ones((3, 3), "B")) > 0
    )


@torch.random.fork_rng(devices=[])
def fit(inputs, labels, seed, steps=800):
    torch.manual_seed(seed)
    net = nn.Sequential(
        nn.Conv2d(4, 16, 3),
        nn.SiLU(),
        nn.Conv2d(16, 24, 3),
        nn.SiLU(),
        nn.Conv2d(24, 1, 3),
        nn.Flatten(),
    ).to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    for _ in range(steps):
        ids = torch.randint(len(inputs), (256,))
        loss = nn.functional.binary_cross_entropy_with_logits(
            net(normalize(inputs[ids]))[:, 0], labels[ids]
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


@torch.no_grad()
def edit(net, image, mask, *, rotations=False):
    y, x = np.nonzero(edge(mask))
    if not len(y):
        return dict.fromkeys(("trim", "add", "both"), mask)
    samples = torch.from_numpy(windows(image, mask, y, x))
    low, high = limits(net, samples, rotations)
    trim = mask.copy()
    trim[y[high < 0.05], x[high < 0.05]] = False
    if not trim.any():
        trim = mask.copy()
    add = mask.copy()
    add[y[low > 0.95], x[low > 0.95]] = True
    return {"trim": trim, "add": add, "both": trim | (add & ~mask)}


def limits(net, samples, rotations):
    batches = []
    for v in samples.split(4096):
        x = normalize(v)
        estimates = torch.stack(
            [net(x.rot90(k, (2, 3)))[:, 0] for k in range(4 if rotations else 1)]
        )
        batches.append(torch.stack([estimates.amin(0), estimates.amax(0)]))
    return torch.cat(batches, 1).sigmoid().numpy()
