"""Predict fine surface detail from surrounding normal colors and gradients."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch
from torch import nn

from localization_metrics import load_mask

from . import blemish
from .data import load_normals, read
from .detail_scale import source
from .logical_scan_check import count
from .role_vacancy_check import GROUPS


def describe(image, mask):
    x, y, w, h = cv.boundingRect(mask.astype("uint8"))
    sy, sx = np.array(image.shape[:2]) / mask.shape
    roi = image[
        round(sy * y) : round(sy * (y + h)), round(sx * x) : round(sx * (x + w))
    ]

    def resize(a):
        return cv.resize(a, (w // 4, h // 4), interpolation=cv.INTER_AREA)

    gray = cv.cvtColor(roi, cv.COLOR_BGR2GRAY).astype("f")
    a = resize(roi).astype("f")
    norm = [a, cv.blur(a, (7, 7)), cv.blur(a, (15, 15))]
    for r in (1, 3, 7):
        k = max(3, 2 * round(sx * r / 2) + 1)
        d = gray - cv.blur(gray, (k, k))
        norm.extend([resize(abs(d)), resize(d * d) ** 0.5, resize(d)])
    b = resize(gray)
    dx, dy = cv.Sobel(b, cv.CV_32F, 1, 0), cv.Sobel(b, cv.CV_32F, 0, 1)
    mag = cv.magnitude(dx, dy)
    norm.extend(
        [
            mag,
            cv.blur(mag, (5, 5)),
            cv.magnitude(cv.blur(dx, (5, 5)), cv.blur(dy, (5, 5))),
        ]
    )
    return np.dstack(norm).astype("float16")


def inputs(a):
    a = a.astype("f")
    color = a[..., :9] / 64 - 2
    # angle independent variation and texture
    context = np.log1p(a[..., 18:21]) / 2 - 1
    detail = np.log1p(a[..., [9, 10, 12, 13, 15, 16]])
    return np.concatenate([color, context, detail], -1)


def params(net, rows):
    mu, raw = net(rows[..., :12]).chunk(2, -1)
    return mu, 0.06 + nn.functional.softplus(raw)


@torch.random.fork_rng(devices=[])
def fit(data, seed, steps=1400):
    torch.manual_seed(seed)
    net = nn.Sequential(
        nn.Linear(12, 48), nn.SiLU(), nn.Linear(48, 48), nn.SiLU(), nn.Linear(48, 12)
    )
    opt = torch.optim.Adam(net.parameters(), lr=0.004)
    train = torch.from_numpy(
        np.concatenate(
            [
                inputs(data[p][::3, ::3]).reshape(-1, 18)
                for p in sorted(data)
                if p.parts[0] == "train"
            ]
        )
    )
    for i in range(steps):
        rows = train[torch.randint(len(train), (768,))]
        mu, sd = params(net, rows)
        loss = (0.5 * ((rows[:, 12:] - mu) / sd) ** 2 + sd.log()).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


@torch.no_grad()
def fields(net, desc):
    a = torch.from_numpy(inputs(desc))
    mu, sd = params(net, a)
    z = ((a[..., 12:] - mu) / sd).numpy()

    return [cv.blur(f, (3, 3)) for f in (a[..., 12].numpy(), z.mean(2), z[..., 0])]


def outline(field, mask):
    x, y, w, h = cv.boundingRect(mask.astype("uint8"))
    peak = field.argmax()
    _, labels = cv.connectedComponents(np.uint8(field >= 0.3 * field.flat[peak]))
    out = np.zeros_like(mask, bool)
    out[y : y + h, x : x + w] = (
        cv.resize(
            np.uint8(labels == labels.flat[peak]),
            (w, h),
            interpolation=cv.INTER_NEAREST,
        )
        > 0
    )
    return out


def calibrate(net, data):
    return blemish.limits_from(
        [
            blemish.peaks(fields(net, data[p]))
            for p in sorted(data)
            if p.parts[0] == "validation"
        ]
    )


def consensus(native, reduced):
    if native is None or reduced is None or not np.any(native & reduced):
        return None
    return native | reduced


def evaluate(root, data, mask, seed, candidates=None, *, index=1):
    net = fit(data, seed)
    limits = calibrate(net, data)
    images = {}
    for p in sorted(data):
        if p.parts[0] != "test":
            continue
        maps = fields(net, data[p])
        peaks = blemish.peaks(maps)
        if not np.any(peaks > limits):
            continue
        group = p.parent.name
        truth = (
            np.zeros_like(mask, bool)
            if group == "good"
            else load_mask(root, group, root / p, mask.shape)
        )
        if candidates is not None and peaks[index] > limits[index]:
            candidates[p] = outline(maps[index], mask)
        options = [
            count(outline(f, mask), truth)[1:] if v > limit else None
            for f, v, limit in zip(maps, peaks, limits, strict=True)
        ]
        images[group + "/" + p.stem] = [int(truth.sum()), peaks, options]
    return {"limits": limits.tolist(), "images": images}


def originals(root, archives, paths, mask):
    data = {}
    for p, image in source(root, archives / (root.name + ".tar.xz"), paths):
        if (
            p in data
            or max(image.shape[:2]) <= 640
            or not np.isclose(
                image.shape[0] / image.shape[1],
                mask.shape[0] / mask.shape[1],
                atol=0.002,
            )
        ):
            raise ValueError(
                "Expected unique original images matching the evaluation aspect ratio"
            )
        data[p] = describe(image, mask)
    if not paths or data.keys() != paths:
        raise ValueError("Incomplete original images")
    return data


def train_pair(native, reduced, seed):
    models = []
    for data, index in ((native, 1), (reduced, 2)):
        net = fit(data, seed)
        models.append((net, calibrate(net, data)[index], index))
    return models


def inspect(models, mask, descriptors, previous):
    if previous.any():
        return previous
    predictions = []
    for (net, limit, index), desc in zip(models, descriptors, strict=True):
        field = fields(net, desc)[index]
        if field.max() <= limit:
            return previous
        predictions.append(outline(field, mask))
    joint = consensus(*predictions)
    return previous if joint is None else joint


def learn(root, archives, seed):
    """Fit on healthy photos only. Provide original and evaluation views at inspection."""
    mask = blemish.region(load_normals(root / "train/good"))
    if mask is None:
        return lambda original, reduced, previous: previous
    return learn_region(root, archives, mask, seed)


def learn_region(root, archives, mask, seed):
    paths = {
        p.relative_to(root)
        for f in ("train/good", "validation/good")
        for p in (root / f).glob("*.png")
    }
    native = originals(root, archives, paths, mask)
    reduced = {p: describe(read(root / p), mask) for p in paths}
    models = train_pair(native, reduced, seed)

    def predict(original, reduced, previous):
        return inspect(
            models, mask, (describe(i, mask) for i in (original, reduced)), previous
        )

    return predict


def collect(root, archives):
    mask = blemish.region(load_normals(root / "train/good"))
    if mask is None:
        return None
    return collect_region(root, archives, mask)


def collect_region(root, archives, mask):
    folders = ["train/good", "validation/good", *("test/" + g for g in GROUPS)]
    paths = {p.relative_to(root) for f in folders for p in (root / f).glob("*.png")}
    data = originals(root, archives, paths, mask)
    candidates = {str(seed): {} for seed in (42, 7)}
    results = {
        "native": {
            s: evaluate(root, data, mask, int(s), d) for s, d in candidates.items()
        }
    }
    data.clear()
    for p in sorted(paths):
        data[p] = describe(read(root / p), mask)
    return finish(root, data, mask, results, candidates)


def finish(root, data, mask, results, candidates):
    results["reduced"] = {}
    results["intersection"] = {}
    for s, original in candidates.items():
        small = {}
        results["reduced"][s] = evaluate(root, data, mask, int(s), small, index=2)
        joint = {}
        for p in sorted(original.keys() & small.keys()):
            group = p.parent.name
            truth = (
                np.zeros_like(mask, bool)
                if group == "good"
                else load_mask(root, group, root / p, mask.shape)
            )
            joint[group + "/" + p.stem] = count(original[p] & small[p], truth)[1:]
        results["intersection"][s] = joint
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archives", type=Path, required=True)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(
        json.dumps(
            {r.name: collect(r, args.archives) for r in args.roots},
            allow_nan=False,
            separators=(",", ":"),
        )
    )
