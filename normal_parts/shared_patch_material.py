"""Learn where mixtures of healthy patch appearances can occur."""

import sys
from dataclasses import dataclass
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import read
from .shared_dense_scale import frame
from .shared_dense_transfer import outline
from .shared_patch_extent import fit, transfer
from .shared_patch_grain import bands, statistics, summarize
from .shared_patch_palette import Palette, examples
from .variant_extent import cluster


def describe(image):
    small = frame(image, 160)
    color = cv.cvtColor(small, cv.COLOR_BGR2YCrCb).astype("f")
    texture = bands(cv.cvtColor(image, cv.COLOR_BGR2GRAY))
    return np.dstack((color, texture[..., 1:]))


def assign(x, centers):
    flat = np.ascontiguousarray(x.reshape(-1, len(centers[0])))
    _, idx = cv.batchDistance(flat, centers, cv.CV_32F, normType=cv.NORM_L2SQR, K=1)
    return idx.reshape(x.shape[:2]).astype("B")


def fractions(labels, n):
    members = np.eye(n, dtype="f")[labels]
    yield members
    for side in (5, 13, 31):
        yield cv.blur(members, (side, side))


def moments(labels, n):
    totals = []
    for i, ids in enumerate(labels):
        for j, x in enumerate(fractions(ids, n)):
            if not i:
                totals.append((x.copy(), x * x))
            else:
                s, q = totals[j]
                s += x
                q += x * x
    result = []
    for s, q in totals:
        mu = s / len(labels)
        spread = np.sqrt(np.maximum(0, q / len(labels) - mu * mu) + 1 / len(labels))
        result.append((mu, spread))
    return result


@dataclass
class Material:
    center: np.ndarray
    scale: np.ndarray
    prototypes: np.ndarray
    normal: list
    groups: tuple = ()
    source: str = "counts"

    @classmethod
    def learn(cls, patches, n=16):
        rng = np.random.default_rng(42)
        samples = np.vstack(
            [
                x.reshape(-1, 6)[rng.choice(x.shape[0] * x.shape[1], 256)]
                for x in patches
            ]
        )
        center = samples.mean(0)
        scale = np.maximum(samples.std(0), np.float32([10, 4, 4, 0.2, 0.2, 0.2]))
        data = (samples - center) / scale
        # Initialize from a reproducible random subset, then Lloyd updates.
        centers = data[rng.choice(len(data), n, replace=False)].copy()
        for _ in range(20):
            labels = assign(data[:, None], centers).ravel()
            for j in range(n):
                subset = data[labels == j]
                if len(subset):
                    centers[j] = subset.mean(0)
        model = cls(center, scale, centers, [])
        labels = [model.encode(p) for p in patches]
        model.normal = moments(labels, n)
        chroma = np.stack([x[..., 1:3].mean((0, 1)) for x in patches])
        model.groups = variants(labels, n, chroma)
        if model.groups:
            model.source = "chroma"
        else:
            model.groups = variants(labels, n)
        return model

    def encode(self, x):
        return assign((x - self.center) / self.scale, self.prototypes)

    def select(self, ids, chroma=None):
        if not self.groups:
            return self.normal
        counts = (
            chroma if self.source == "chroma" else histogram(ids, len(self.prototypes))
        )
        if counts is None:
            raise ValueError("Chroma required for this reference")
        return min(self.groups, key=lambda item: np.linalg.norm(item[0] - counts))[1]

    def features(self, ids, conditional=False, chroma=None):
        normal = self.select(ids, chroma) if conditional else self.normal
        return differences(ids, len(self.prototypes), normal)


def differences(ids, n, normal):
    values = []
    for x, (mu, spread) in zip(fractions(ids, n), normal, strict=True):
        z = (x - mu) / spread
        excess = np.maximum(0, z).max(axis=-1)
        short = np.maximum(0, -z).max(axis=-1)
        difference = np.abs(x - mu).sum(axis=-1)
        values.extend((excess, short, difference))
    return np.log1p(np.dstack(values))


def histogram(ids, n):
    return np.bincount(ids.ravel(), minlength=n).astype("f") / ids.size


def variants(labels, n, rows=None):
    """Reuse the separation and minimum-size tests from the variant extent study."""
    if rows is None:
        rows = np.stack([histogram(ids, n) for ids in labels])
    if len(rows) < 6 or rows.std(0).max() < 0.01:
        return ()
    score, ids = max((cluster(rows, k, 42) for k in range(2, 7)), key=lambda a: a[0])
    if score < 0.75 or np.bincount(ids).min() < 0.1 * len(labels):
        return ()
    return tuple(
        (
            rows[ids == j].mean(0),
            moments([labels[i] for i in np.flatnonzero(ids == j)], n),
        )
        for j in np.unique(ids)
    )


def samples(ref, labels):
    rows = []
    rng = np.random.default_rng(42)
    for i, ids in enumerate(labels):
        moved, mask = transfer(
            ids[..., None], labels[(i + 1) % len(labels)][..., None], rng
        )
        x = ref.features(moved[..., 0]).reshape(-1, 12)
        y = mask.ravel()
        idx = np.concatenate([rng.choice(np.flatnonzero(y == v), 256) for v in (0, 1)])
        rows.append(np.column_stack((x[idx], y[idx])))
    return np.vstack(rows)


def collect(root):
    paths = sorted(root.glob("train/good/*.png"))
    if len(paths) < 288:
        raise ValueError("Need 288 healthy training photos")
    patches = []
    colors = []
    for path in paths[:288]:
        image = read(path)
        colors.append(frame(image, 160))
        patches.append(describe(image))
    palette = Palette.learn(colors[:192])
    material = Material.learn(patches[:192])
    labels = [material.encode(x) for x in patches[192:]]
    return (
        (palette, material),
        examples(palette, colors[192:])[0],
        samples(material, labels),
    )


def point(x):
    out = x.copy()
    out[..., 3:12] = 0
    return out


def scores(im, refs, models):
    palette, ref = refs
    x = palette.features(frame(im, 160))
    patch = describe(im)
    labels = ref.encode(patch)
    z = ref.features(labels)
    context = (
        ref.features(labels, True, patch[..., 1:3].mean((0, 1))) if ref.groups else None
    )
    fields = {"distance": np.expm1(z[..., 6])}
    for seed, (color, local, mix, other) in models.items():
        fields[f"shared_{seed}"] = color(x)
        fields[f"point_{seed}"] = local(point(z))
        fields[f"mix_{seed}"] = mix(z)
        fields[f"excluded_{seed}"] = other(z)
        fields[f"context_{seed}"] = (
            mix(context) if context is not None else fields[f"mix_{seed}"]
        )
    return fields


def masks(fields, limits, shape, seed):
    color = f"shared_{seed}"
    base = outline(fields[color], limits[color], shape)
    yield "shared", base
    for name in ("distance", "point", "mix", "excluded", "context"):
        key = "distance" if name == "distance" else f"{name}_{seed}"
        shift = limits[key] / 2 if name == "distance" else 0
        pred = outline(fields[key] - shift, limits[key] - shift, shape)
        yield name, pred
        yield "plus_" + name, base | pred


def evaluate(root, refs, models):
    limits = {}
    for path in sorted(root.glob("validation/good/*.png")):
        for name, value in scores(read(path), refs, models).items():
            limits[name] = max(limits.get(name, 0.0), float(value.max()))
    results = {}
    labels = []
    for path in sorted(root.glob("test/*/*.png")):
        im = read(path)
        fields = scores(im, refs, models)
        label = path.parent.name
        labels.append(label)
        shape = im.shape[:2]
        gt = (
            np.zeros(shape, bool)
            if label == "good"
            else load_mask(root, label, path, shape)
        )
        for seed in models:
            for key, mask in masks(fields, limits, shape, seed):
                results.setdefault((seed, key), []).append(statistics(mask, gt))
    for group in ("logical", "structural", "combined"):
        ids = [
            i
            for i, name in enumerate(labels)
            if group == "combined" or name in ("good", group + "_anomalies")
        ]
        subset = {key: [rows[i] for i in ids] for key, rows in results.items()}
        for (seed, key), rows in subset.items():
            value = summarize(rows, subset[seed, "shared"])
            yield f"{root.name} {key}_{seed} {group} {value}"


def run(roots):
    if len(roots) != 5 or len({p.resolve() for p in roots}) != 5:
        raise ValueError("Expected five different collections")
    refs, colors, groups = zip(*(collect(root) for root in roots), strict=True)
    fixed = tuple(point(g) for g in groups)
    shared = {s: (fit(colors, s), fit(fixed, s), fit(groups, s)) for s in (42, 7)}
    for i, root in enumerate(roots):
        print(
            root.name,
            "variants",
            refs[i][1].source,
            len(refs[i][1].groups),
            file=sys.stderr,
            flush=True,
        )
        other = groups[:i] + groups[i + 1 :]
        models = {s: (*pair, fit(other, s)) for s, pair in shared.items()}
        yield from evaluate(root, refs[i], models)


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for line in run(list(map(Path, sys.argv[1:]))):
        print(line, flush=True)
