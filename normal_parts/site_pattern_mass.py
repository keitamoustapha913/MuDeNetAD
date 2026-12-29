"""Find locally distinctive patterns whose total changes little across good photos."""

import cv2 as cv
import numpy as np
import torch

from .data import read


def photos(root):
    def group(part):
        return np.stack(
            [
                cv.resize(
                    cv.cvtColor(read(p), cv.COLOR_BGR2GRAY),
                    (128, 128),
                    interpolation=cv.INTER_AREA,
                )
                for p in sorted((root / part).glob("*.png"))
            ]
        )

    return (
        group("train/good"),
        group("validation/good"),
        np.concatenate([group("test/good"), group("test/logical_anomalies")]),
    )


def context(image):
    x = image.astype("f") / 255
    channels = [x]
    for width in (3, 5, 9, 15):
        mu = cv.blur(x, (width, width))
        std = np.maximum(cv.blur(x * x, (width, width)) - mu * mu, 0) ** 0.5
        channels.extend([mu, std])
    return np.stack(channels, -1)


def vocabulary(bank, seed, count=128):
    rng = np.random.default_rng(seed)
    train = np.concatenate(
        [context(x).reshape(-1, 9)[rng.integers(x.size, size=128)] for x in bank]
    )
    cv.setRNGSeed(seed)
    return cv.kmeans(
        train, count, None, (cv.TERM_CRITERIA_MAX_ITER, 15, 0), 1, cv.KMEANS_PP_CENTERS
    )[2]


def encode(words, images):
    def assign(x):
        _, ids = cv.batchDistance(
            context(x).reshape(-1, 9), words, cv.CV_32F, normType=cv.NORM_L2SQR, K=1
        )
        return ids.reshape(x.shape)

    return np.stack([assign(x) for x in images]).astype(np.uint8)


def blocks(ids, count):
    n, h, w = ids.shape
    tiles = (
        ids.reshape(n, 4, h // 4, 4, w // 4)
        .transpose(0, 1, 3, 2, 4)
        .reshape(-1, h * w // 16)
    )
    return (
        np.stack([np.bincount(row, minlength=count) for row in tiles])
        .reshape(n, 16, count)
        .astype("f")
    )


@torch.random.fork_rng(devices=[])
def learn(words, hist, seed, steps=600, *, signed=False):
    torch.manual_seed(seed)
    nn = torch.nn
    x = torch.from_numpy(words)
    x = (x - x.mean(0)) / x.std(0).clamp_min(0.01)
    net = nn.Sequential(
        nn.Linear(x.shape[1], 48),
        nn.SiLU(),
        nn.Linear(48, 32),
        nn.SiLU(),
        nn.Linear(32, 4),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.005)
    z = torch.from_numpy(hist)
    z = z - z.mean(0)
    z = z / z.square().sum(-1).mean().sqrt().clamp_min(1)
    for _ in range(steps):
        p = net(x)
        if not signed:
            p = p.softmax(0)
        y = z[torch.randint(len(z), (64,))] @ p
        scale = (y.square().sum(1).mean(0) + 1e-10).sqrt()
        local = y.flatten(0, 1) / scale
        ratio = (y.sum(1) / scale).square().mean(0)
        loss = (
            ratio.clamp_min(1e-7).log().mean()
            + 0.5 * ((local.T @ local / len(y) - torch.eye(4)) ** 2).sum()
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    p = net(x).detach()
    return (p if signed else p.softmax(0)).numpy()


def axes(hist):
    """Linear controls maximize block variation relative to whole-photo variation."""
    a = hist.astype(float)
    a -= a.mean(0)
    full = a.sum(1)
    flat = a.reshape(-1, hist.shape[-1])
    mixed = flat.T @ flat / len(a)
    actual = full.T @ full / len(a)
    ridge = max(np.trace(actual) * 0.0001, 1e-10)
    e, u = np.linalg.eigh(actual + np.eye(len(mixed)) * ridge)
    w = u / np.sqrt(e)
    _, r = np.linalg.eigh(w.T @ mixed @ w)
    return (w @ r[:, ::-1])[:, :4]


def mobility(bank, p):
    result = []
    for a in p.T:
        y = a[bank]
        result.append(y.var(0).mean() / max(y.var(), 1e-15))
    return np.array(result)


def predict(bank, hist, p):
    from .conserved import support

    train, val, test = [x.sum(1) @ p for x in hist]

    def score(y):
        z = (y - train.mean(0)) / train.std(0).clip(0.0001)
        return np.square(z).sum(1)

    alarm = score(test) > score(val).max()
    weight = sum(a[bank].var(0) for a in (p / p.std(0).clip(1e-12)).T)
    mask = support(
        cv.resize(np.sqrt(weight).astype("f"), (16, 16), interpolation=cv.INTER_AREA)
    )
    return alarm[:, None] & mask.ravel()


def proposals(group, seed):
    words = vocabulary(group[0], seed)
    bank, val, test = [encode(words, x) for x in group]
    hist = [blocks(x, len(words)) for x in (bank, val, test)]
    linear = axes(hist[0])
    movement = mobility(bank, linear)
    models = [
        linear,
        learn(words, hist[0], seed),
        learn(words, hist[0], seed, signed=True),
    ]
    return movement, [predict(bank, hist, p) for p in models]


def combine(base, more, movement):
    fallback = base | (~base.any(1)[:, None] & more)
    return fallback, fallback if np.all(movement > 0.5) else base
