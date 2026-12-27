"""Segment unfamiliar material conditioned on the expected mobile inventory."""

import cv2 as cv
import numpy as np
import torch
from torch.nn import functional as F

from .discontinuity import SurfaceNet
from .faint_copy import examples
from .mobile_residue import grow
from .mobile_texture import strongest
from .texture_residual import hull


def channels(gray, expected):
    detail = gray.astype("f") - cv.GaussianBlur(gray, (9, 9), 2)
    return np.dstack(
        [gray, np.uint8((128 + detail * 6).clip(0, 255)), np.uint8(expected) * 255]
    )


def insert(gray, bank, rng):
    im, mask, center = bank[rng.integers(len(bank))]
    n = len(gray)
    mat = cv.getRotationMatrix2D(
        tuple(center), rng.uniform(0, 360), rng.uniform(0.75, 3.8)
    )
    mat[:, 2] += rng.uniform(0.2, 0.8, 2) * n - center
    obj = cv.cvtColor(im, cv.COLOR_BGR2GRAY)
    mean = obj[mask > 0].mean()
    surface = cv.warpAffine(obj.astype("f") - mean, mat, (n, n))
    support = cv.warpAffine(mask, mat, (n, n))
    surface = surface * rng.uniform(0.15, 1) + rng.uniform(15, 220)
    alpha = cv.GaussianBlur(support, (7, 7), rng.uniform(0.5, 1.8)) * rng.uniform(
        0.4, 1
    )
    return np.uint8(np.clip(gray + alpha * (surface - gray), 0, 255)), support


def train_copy(train, model, seed, steps=900):
    bank = examples(
        [
            cv.resize(im, None, fx=0.5, fy=0.5, interpolation=cv.INTER_AREA)
            for im in train
        ]
    )
    if not bank:
        raise ValueError("No recurring objects")
    data = np.stack(
        [
            np.dstack(
                [
                    cv.cvtColor(im, cv.COLOR_BGR2GRAY),
                    model.long_mask(im) | model.compact(im),
                ]
            )
            for im in train
        ]
    )
    x, y, w, h = cv.boundingRect(np.uint8(model.region))
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    net = SurfaceNet(3).to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    n = 72
    if min(w, h) < n:
        raise ValueError("Mobile region too small for training crops")
    for step in range(steps):
        if step == steps * 4 // 5:
            opt.param_groups[0]["lr"] = 0.0006
        batch = []
        targets = []
        for j, (k, v, u) in enumerate(
            rng.integers([0, y, x], [len(train), y + h - n + 1, x + w - n + 1], (20, 3))
        ):
            patch = data[k, v : v + n, u : u + n]
            gray = patch[:, :, 0]
            target = np.zeros((n, n), "f")
            if j % 3:
                gray, target = insert(gray, bank, rng)
            batch.append(channels(gray, patch[:, :, 1]))
            targets.append(target)
        pred = net(torch.from_numpy(np.stack(batch)))
        truth = F.avg_pool2d(torch.from_numpy(np.stack(targets)), 2)
        loss = F.binary_cross_entropy_with_logits(
            pred, truth, pos_weight=torch.tensor(2.0)
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


def responses(model, net, im):
    expected = model.long_mask(im) | model.compact(im)
    gray = cv.cvtColor(im, cv.COLOR_BGR2GRAY)
    field = cv.resize(net.raw(channels(gray, expected)), im.shape[1::-1])
    out = {}
    for name, valid in [
        ("any", model.region),
        ("free", model.region & ~grow(expected, 5)),
    ]:
        for level in (0, 2, 4):
            score, mask = strongest(valid & (field > level))
            out[name + str(level)] = (score, mask)
    return out


def calibrate(model, net, val):
    if not len(val):
        raise ValueError("Need normal validation images")
    limits = {}
    for im in val:
        for key, (score, _) in responses(model, net, im).items():
            limits[key] = max(score, limits.get(key, 0))
    return limits


def outlines(mask):
    return mask, grow(mask, 5), hull(mask)


@torch.no_grad()
def embedding(model, net, im):
    expected = model.long_mask(im) | model.compact(im)
    gray = cv.cvtColor(im, cv.COLOR_BGR2GRAY)
    x = (
        torch.from_numpy(channels(gray, expected)[None]).permute(0, 3, 1, 2).float()
        / 128
        - 1
    )
    local = net.first(x)
    deep = net.context(local)
    merged = torch.cat(
        [
            local,
            F.interpolate(
                deep, size=local.shape[-2:], mode="bilinear", align_corners=False
            ),
        ],
        1,
    )
    head = net.head[:-1](merged)
    feats = (
        torch.cat(
            [
                F.avg_pool2d(local, 2, ceil_mode=True),
                deep,
                F.avg_pool2d(head, 2, ceil_mode=True),
            ],
            1,
        )[0]
        .permute(1, 2, 0)
        .numpy()
    )
    valid = model.region & ~grow(expected, 15)
    return feats, cv.resize(
        np.uint8(valid), feats.shape[1::-1], interpolation=cv.INTER_NEAREST
    ) > 0


def fit_distance(samples):
    x = np.concatenate(samples)
    if len(x) < 2:
        raise ValueError("Too few normal features")
    mean = x.mean(0)
    cov = np.cov(x.T)
    prec = np.linalg.inv(
        cov + np.eye(len(mean)) * max(np.trace(cov) / len(mean) * 0.01, 1e-10)
    )
    return mean, np.float32(prec)


def distances(features, valid, metric):
    mean, prec = metric
    x = features - mean
    d = ((x @ prec) * x).sum(2)
    d[~valid] = 0
    return d


def agreement(model, im):
    _, neural, long, _ = model.fields(im)
    return float((neural & long).sum() / max(1, long.sum()))


def learn_metric(model, net, train):
    samples = []
    for im in train[::4]:
        f, v = embedding(model, net, im)
        samples.append(f[v][::5])
    metric = fit_distance(samples)
    d = np.concatenate(
        [
            distances(x[None], np.ones((1, len(x)), bool), metric).ravel()
            for x in samples
        ]
    )
    return metric, np.percentile(d, [97, 99, 99.9, 99.99])


def candidates(model, net, im, metric, levels):
    f, v = embedding(model, net, im)
    field = distances(f, v, metric)
    opts = {}
    for i, level in enumerate(levels):
        active = field > level
        _, labels = cv.connectedComponents(np.uint8(grow(active, 3)))
        counts = np.bincount(labels[active], minlength=1)
        mask = (
            cv.resize(
                np.uint8(active & (labels == counts.argmax())),
                im.shape[1::-1],
                interpolation=cv.INTER_NEAREST,
            )
            > 0
        )
        opts[str(i)] = (int(counts.max()), mask)
    return opts


def limits_from(cal):
    if not cal:
        raise ValueError("Missing validation responses")
    return min(a for a, _ in cal), {
        k: max(q[k] for _, q in cal) for k in ("0", "1", "2", "3")
    }


def choose(scores, limits, agreement_score, prior, mode="full"):
    minimum, peaks = limits
    if mode == "before" or agreement_score < minimum:
        return None
    broad, middle, rare = (scores[k] for k in ("0", "1", "2"))
    # Areas are counted at stride four. Compare them to the full-resolution prior.
    if mode == "broad":
        return ("0", 0) if broad > peaks["0"] and not prior else None
    if (
        (
            mode in ("full", "weak", "raw", "hull")
            and broad > peaks["0"]
            and prior < 16 * broad
        )
        and broad > 2 * middle
        and 10 * rare < middle
    ):
        return "0", {"raw": 0, "weak": 1}.get(mode, 2)
    if (
        mode in ("full", "strong")
        and all(scores[k] > peaks[k] for k in peaks)
        and 16 * middle < prior < 32 * middle
    ):
        return "1", 0
    return None


def predict(model, net, metric, levels, limits, im, prior):
    opts = candidates(model, net, im, metric, levels)
    selected = choose(
        {k: v[0] for k, v in opts.items()},
        limits,
        agreement(model, im),
        int(prior.sum()),
    )
    if selected is None:
        return prior
    key, index = selected
    return outlines(opts[key][1])[index]
