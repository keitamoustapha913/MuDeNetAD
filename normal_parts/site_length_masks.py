"""Discover two recurring lengths and teach a network their pixel locations."""

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from localization_metrics import load_mask

from . import site_contrast_inventory as ci
from .site_set_completion_check import report


def blobs(im, threshold, width):
    mask = cv.morphologyEx(
        np.uint8(im > threshold),
        cv.MORPH_OPEN,
        cv.getStructuringElement(cv.MORPH_ELLIPSE, (width, width)),
    )
    rs = []
    for c in cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[0]:
        (x, y), (w, h), ang = cv.minAreaRect(c)
        if min(w, h) < 1:
            continue
        if w < h:
            w, h, ang = h, w, ang + 90
        rs.append((w / h, w, h, x, y, ang, cv.contourArea(c)))
    return sorted(rs, reverse=True)


def find_modes(images):
    levels = np.percentile(np.stack(images[::15]), [88, 90, 92, 94, 96, 98])
    best = None
    for t in levels:
        mat = np.array(
            [
                np.bincount(
                    [round(b[1]) for b in blobs(im, t, 5) if b[0] > 2.5 and b[1] >= 25],
                    minlength=400,
                )[:400]
                for im in images[::6]
            ]
        )
        hist = np.stack([np.convolve(x, np.ones(5), "same") for x in mat])
        rate = (hist == 1).mean(0)
        i = rate.argmax()
        valid = np.abs(np.arange(len(rate)) - i) > max(6, i * 0.15)
        j = (rate * valid).argmax()
        score = 0.0 if i == j else ((hist[:, i] == 1) & (hist[:, j] == 1)).mean()
        if best is None or score > best[0]:
            best = score, t, sorted([int(i), int(j)])
    return best


def label(im, t, sizes):
    rows = blobs(im, t, 5)
    y = np.zeros_like(im)

    for i, w in enumerate(sizes):
        matches = [b for b in rows if b[0] > 2.5 and abs(round(b[1]) - w) <= 2]
        if len(matches) != 1:
            return None
        _, length, width, x, z, a, _ = matches[0]

        box = cv.boxPoints(((x, z), (length, width), a))
        cv.fillConvexPoly(y, np.int32(np.rint(box)), i + 1)
    return y


def prep(images, params):
    _, t, sizes = params
    data = []
    for i, im in enumerate(images):
        pair = label(im, t, sizes)
        if pair is not None:
            data.append((i, pair))
    return np.array([d[0] for d in data]), np.stack([d[1] for d in data])


def tensor(images):
    return torch.from_numpy(np.stack(images))[:, None].float() / 127.5 - 1


def train_full(images, data, seed, steps=450):
    torch.manual_seed(seed)
    ids, labels = data
    inp = tensor([images[i] for i in ids])
    target = torch.from_numpy(labels[:, None]).float()
    net = nn.Sequential(
        nn.Conv2d(1, 12, 5, 2, 2),
        nn.BatchNorm2d(12),
        nn.SiLU(),
        nn.Conv2d(12, 24, 3, 2, 1),
        nn.BatchNorm2d(24),
        nn.SiLU(),
        nn.Conv2d(24, 32, 3, 2, 1),
        nn.BatchNorm2d(32),
        nn.SiLU(),
        nn.Conv2d(32, 32, 3, padding=2, dilation=2),
        nn.BatchNorm2d(32),
        nn.SiLU(),
        nn.Conv2d(32, 32, 3, padding=1),
        nn.BatchNorm2d(32),
        nn.SiLU(),
        nn.Conv2d(32, 32, 3, padding=1),
        nn.BatchNorm2d(32),
        nn.SiLU(),
        nn.Conv2d(32, 192, 1),
        nn.PixelShuffle(8),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    for _ in range(steps):
        idx = torch.randint(len(ids), (4,))
        dims = tuple(i for i in (2, 3) if torch.rand(()) > 0.5)
        x = inp[idx].flip(dims)
        y = target[idx].flip(dims)[:, 0].long()
        logits = net(x)[:, :, : x.size(2), : x.size(3)]
        loss = F.cross_entropy(logits, y, weight=torch.tensor([0.35, 1.0, 1.0]))
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


@torch.no_grad()
def predict(net, images):
    x = tensor(images)
    return torch.cat(
        [
            net(batch).softmax(1)[:, 1:, : x.size(2), : x.size(3)]
            for batch in x.split(10)
        ]
    ).numpy()


def compact(images, val, test, seed, model, *, with_evidence=False):
    t, k, cut, gap = model
    rows, x = ci.examples(images, t, k)
    clean, v = ci.examples(val, t, k)
    candidates, z = ci.examples(test, t, k)
    pop = ci.peaks.Population(len(t) // 2, k, cut, gap)
    region = ci.peaks.support(
        tuple(2 * s for s in images[0].shape), rows[:, :k, 1:], 2 * pop.radius
    )
    net = ci.mobile.fit(x, k, seed)
    valid = ci.mobile.rescore(net, v, clean)
    limit = ci.mobile.cutoff(valid, k)

    classifier, expected, rate = ci.peaks.analyze(
        ci.features(x[:, :k], 3), ci.features(v[:, :k], 3), seed
    )
    if (
        ((valid[:, :, 0] > limit).sum(1) == k).mean() < 0.95
        or rate < 0.95
        or not 0 < expected < k
    ):
        return None
    with torch.no_grad():
        labels = classifier(torch.from_numpy(ci.features(z, 3))).squeeze(-1).numpy() > 0
        data = torch.from_numpy(z).flatten(0, 1).unsqueeze(1)
        values = (
            torch.cat([net(ci.mobile.sets.normalize(b)) for b in data.split(256)])
            .numpy()
            .reshape(z.shape[:2])
        )
    predictions = np.stack(
        [
            ci.peaks.outline(pop, region, p, a > limit, l, expected, True)
            for p, a, l in zip(candidates, values, labels, strict=True)
        ]
    )
    if with_evidence:
        return (
            predictions,
            region,
            (x, v, z, candidates, values - limit, classifier, expected),
        )
    return predictions, region


def single(mask):
    sizes = cv.connectedComponentsWithStats(mask.astype("B"))[2][1:, cv.CC_STAT_AREA]
    return len(sizes) > 0 and sizes.max() >= 0.9 * sizes.sum()


def alarms(v, t, region):
    q = v.sum((2, 3))
    total = q.sum(1)
    fraction = q[:, 0] / total.clip(0.001)
    probs = t.sum((2, 3))
    s = probs.sum(1)
    ratio = probs[:, 0] / s.clip(0.001)
    missing = s < total.min()
    unusual = (
        missing
        | (s > total.max())
        | (ratio < fraction.min())
        | (ratio > fraction.max())
    )
    for i, flag in enumerate(unusual):
        local = np.repeat(np.repeat(t[i].sum(0) > 0.5, 2, axis=0), 2, axis=1)
        one = single(local[::2, ::2])
        yield (
            local * flag,
            region if missing[i] else local * flag,
            region if missing[i] and one else local * flag,
        )


def compare(base, region, v, t, truth):
    rows = []
    for b, m, options in zip(base, truth, alarms(v, t, region), strict=True):
        if m is None:
            m = np.zeros_like(b)
        preds = [b] + [b if b.any() else o for o in options]
        rows.append([[p.sum(), m.sum(), (p & m).sum()] for p in preds])
    return np.array(rows)


def direct(images, params):
    _, level, sizes = params
    fields = []
    for im in images:
        result = np.zeros((2, *im.shape), "f")
        for ratio, length, width, x, y, a, _ in blobs(im, level, 5):
            if ratio <= 2.5 or length < 25:
                continue
            i = np.argmin(np.abs(np.array(sizes) - length))
            box = cv.boxPoints(((x, y), (length, width), a))
            cv.fillConvexPoly(result[i], np.int32(np.rint(box)), 1)
        fields.append(result)
    return np.stack(fields)


def evaluate(root):
    train, val = (
        [ci.small(p) for p in sorted(root.glob(pattern))]
        for pattern in ("train/good/*.png", "validation/good/*.png")
    )
    params = find_modes(train)
    print(root.name, params, flush=True)
    if params[0] <= 0.5:
        return
    data = prep(train, params)
    model = ci.discover(train)
    if model is None or model[-1] <= 0:
        return
    print("training pairs", len(data[0]), flush=True)
    paths = sorted(root.glob("test/*/*.png"))
    test = [ci.small(p) for p in paths]
    reference = direct(val, params), direct(test, params)
    for seed in [42, 7]:
        baseline = compact(train, val, test, seed, model)
        if baseline is None:
            continue
        with torch.random.fork_rng(devices=[]):
            net = train_full(train, data, seed)
        valid = predict(net, val)
        fields = predict(net, test)
        truth = [
            None
            if p.parent.name == "good"
            else load_mask(root, p.parent.name, p, baseline[1].shape)
            for p in paths
        ]
        control = compare(*baseline, *reference, truth)
        results = np.concatenate(
            [compare(*baseline, valid, fields, truth), control[:, -1:]], axis=1
        )
        report(f"{root.name} {seed}", results, [p.parent.name for p in paths])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    torch.set_num_threads(1)
    cv.setNumThreads(1)
    for root in parser.parse_args().roots:
        evaluate(root)
