"""Find conflicting local predictions of a product's latent appearance group."""

import cv2 as cv
import numpy as np
import torch
from scipy.cluster.vq import kmeans2
from scipy.spatial.distance import cdist
from torch import nn


def describe(im):
    x = cv.resize(im, (96, 96), interpolation=cv.INTER_AREA).astype("f")
    smooth = cv.blur(x, (5, 5))
    spread = np.sqrt(np.maximum(0, cv.blur(x * x, (5, 5)) - smooth * smooth))
    return np.concatenate([x, smooth, spread], 2)


def discover(train):
    views = np.stack(
        [
            cv.resize(im[:, :, :3], (12, 12), interpolation=cv.INTER_AREA).ravel()
            for im in train
        ]
    )
    distance = cdist(views, views)
    best = None
    for k in range(2, 7):
        _, labels = kmeans2(views, k, iter=30, minit="++", seed=42)
        count = np.bincount(labels, minlength=k)
        if count.min() < max(2, len(train) // 20):
            continue
        means = distance @ np.eye(k)[labels] / count
        i = np.arange(len(train))
        own = means[i, labels] * count[labels] / (count[labels] - 1)
        means[i, labels] = np.inf
        other = means.min(1)
        quality = np.mean((other - own) / np.maximum(other, 1e-6))
        if best is None or quality > best[0]:
            best = float(quality), labels
    if best is None:
        raise ValueError("No supported partition")
    return best


def relevance(train, labels):
    x = train[:, :, :, :3]
    mean = x.mean(0)
    between = sum(
        (labels == j).mean() * (x[labels == j].mean(0) - mean) ** 2
        for j in np.unique(labels)
    )
    return between.sum(2) / (x.var(0).sum(2) + 75)


def fit(train, labels, seed, steps=400):
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        k = int(labels.max()) + 1
        net = nn.Sequential(
            nn.Linear(train.shape[-1], 32),
            nn.SiLU(),
            nn.Linear(32, 32),
            nn.SiLU(),
            nn.Linear(32, k),
        )
        x = torch.from_numpy(train.reshape(len(train), -1, train.shape[-1])) / 64
        y = torch.as_tensor(labels, dtype=torch.long)
        opt = torch.optim.AdamW(net.parameters(), lr=0.005)
        for _ in range(steps):
            i = torch.randint(len(x), (1024,))
            j = torch.randint(x.shape[1], (1024,))
            loss = nn.functional.cross_entropy(net(x[i, j]), y[i])
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net.eval()


@torch.no_grad()
def predict(net, train, labels, query):
    prior = np.bincount(labels) / len(labels)
    weight = relevance(train, labels)
    masks = []
    scores = []
    for batch in np.array_split(query, (len(query) + 7) // 8):
        logits = net(torch.from_numpy(batch) / 64) - torch.tensor(
            np.log(prior), dtype=torch.float32
        )
        prob = logits.softmax(-1).numpy()
        top = np.sort(prob, axis=-1)
        confidence = top[..., -1] - top[..., -2]
        winner = prob.argmax(-1)
        evidence = np.eye(len(prior), dtype="f")[winner] * confidence[..., None]
        raw = evidence.mean((1, 2))
        weighted = (evidence * weight[None, :, :, None]).mean((1, 2))
        peak = np.stack(
            [cv.blur(im, (9, 9)).reshape(-1, len(prior)).max(0) for im in evidence]
        )
        scores.append(
            np.stack(
                [np.sort(stat, axis=1)[:, -2] for stat in (raw, weighted, peak)], 1
            )
        )
        masks.append(
            np.stack(
                [
                    confidence,
                    confidence * np.sqrt(weight),
                    np.repeat(weight[None], len(batch), axis=0),
                ],
                1,
            )
        )
    return np.concatenate(scores), np.concatenate(masks).astype("f")
