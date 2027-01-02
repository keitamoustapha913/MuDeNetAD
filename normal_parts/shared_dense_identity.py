"""Predict a patch's healthy color distribution without seeing its center."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .data import read
from .shared_dense_scale import test_examples
from .shared_dense_transfer import metrics


def grid(image):
    h, w = image.shape[:2]
    h, w = h // 8, w // 8
    return (
        cv.resize(image[: 8 * h, : 8 * w], (w, h), interpolation=cv.INTER_AREA).astype(
            "f"
        )
        / 127.5
        - 1
    )


def context(x):
    """Two rings of eight nonoverlapping cells. Outside cells use a sentinel."""
    h, w = x.shape[:2]
    pad = np.pad(x, ((3, 3), (3, 3), (0, 0)), constant_values=-2)
    return np.concatenate(
        [
            pad[3 + i : 3 + i + h, 3 + j : 3 + j + w]
            for r in (1, 3)
            for i in (-r, 0, r)
            for j in (-r, 0, r)
            if i or j
        ],
        axis=-1,
    )


def palette(colors, seed):
    rng = np.random.default_rng(seed)
    x = colors.reshape(-1, 3)
    sample = x[rng.choice(len(x), 32768)]
    cv.setRNGSeed(seed)
    return torch.from_numpy(
        cv.kmeans(
            sample,
            32,
            None,
            (cv.TERM_CRITERIA_MAX_ITER, 30, 0.0),
            1,
            cv.KMEANS_PP_CENTERS,
        )[2]
    )


def fit(images, seed, steps=700):
    centers = palette(images, seed)
    x = torch.from_numpy(np.stack([context(im) for im in images])).reshape(-1, 48)
    colors = torch.from_numpy(images.reshape(-1, 3))
    labels = torch.cat([torch.cdist(v, centers).argmin(1) for v in colors.split(8192)])
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = nn.Sequential(
            nn.Linear(48, 64),
            nn.SiLU(),
            nn.Linear(64, 64),
            nn.SiLU(),
            nn.Linear(64, len(centers)),
        )
        opt = torch.optim.AdamW(model.parameters(), lr=0.004)
        for step in range(steps):
            idx = torch.randint(len(x), (1024,))
            loss = nn.functional.cross_entropy(model(x[idx]), labels[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model.eval(), centers


def select(bank, reference, queries, observed, k=8):
    """At each site, rank healthy photos using only the distributions predicted from context."""
    affinity = queries @ reference.transpose(1, 2)
    chosen = affinity.topk(k, dim=-1).indices
    near = bank[torch.arange(len(bank))[:, None, None], chosen]
    return (observed[:, :, None] - near).norm(dim=-1).amin(-1)


@torch.no_grad()
def distances(state, train, images):
    model, centers = state
    h, w = train.shape[1:3]

    def encode(batch):
        x = torch.from_numpy(np.stack([context(v) for v in batch]))
        return (
            model(x)
            .softmax(-1)
            .reshape(len(batch), -1, len(centers))
            .transpose(0, 1)
            .contiguous()
        )

    def positions(batch):
        return (
            torch.from_numpy(np.stack(batch))
            .reshape(len(batch), -1, 3)
            .transpose(0, 1)
            .contiguous()
        )

    bank = positions(train)
    reference = torch.cat(
        [encode(train[i : i + 12]) for i in range(0, len(train), 12)], dim=1
    ).sqrt()
    for start in range(0, len(images), 12):
        batch = images[start : start + 12]
        observed = positions(batch)
        probs = encode(batch)
        distance = torch.cdist(
            observed, bank, compute_mode="donot_use_mm_for_euclid_dist"
        )
        selected = select(bank, reference, probs.sqrt(), observed)
        discrepancy = (observed - probs @ centers).norm(dim=-1)
        gap = (observed[:, :, None] - centers).square().sum(-1)
        surprise = -(probs.clamp_min(1e-12).log() - gap / (2 * 0.08**2)).logsumexp(-1)
        out = torch.stack(
            [
                distance.amin(-1),
                distance[:, :, :8].amin(-1),
                selected,
                discrepancy,
                surprise.clamp_min(0).sqrt(),
            ]
        )
        yield from out.permute(2, 1, 0).reshape(len(batch), h, w, -1).numpy()


def evaluate(root):
    train = np.stack(
        [grid(read(p)) for p in sorted(root.glob("train/good/*.png"))[:96]]
    )
    valid = [grid(read(p)) for p in sorted(root.glob("validation/good/*.png"))]
    test, truth = test_examples(root)
    images = valid + [grid(im) for im in test]
    for seed in (42, 7):
        state = fit(train, seed)
        maps = np.stack([cv.blur(x, (3, 3)) for x in distances(state, train, images)])
        for name, field in zip(
            ("all", "first", "matched", "expected", "surprise"),
            maps.transpose(3, 0, 1, 2),
            strict=True,
        ):
            half = float(field[: len(valid)].max()) / 2
            yield f"{root.name} {seed} {name} real {metrics(field[len(valid) :] - half, truth, half)}"


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for root in map(Path, sys.argv[1:]):
        for line in evaluate(root):
            print(line, flush=True)
