"""Recognize unusual combinations of fine and coarse texture on familiar materials."""

import sys
from dataclasses import dataclass
from pathlib import Path

import cv2 as cv
import numpy as np
import torch
from scipy.ndimage import distance_transform_edt

from localization_metrics import load_mask

from .data import read
from .shared_dense_scale import frame
from .shared_dense_transfer import outline
from .shared_patch_extent import fit, pools, transfer
from .shared_patch_palette import Palette, examples
from .shared_patch_transfer import Reference


def bands(gray):
    """Measure deviations from successively smoother appearances before reducing resolution."""
    source = gray.astype("f")
    x = source
    values = []
    for width in (3, 9, 25):
        smooth = cv.blur(source, (width, width))
        values.append(np.log1p(frame(cv.absdiff(x, smooth), 160)))
        x = smooth
    mean = frame(x, 160) / 255
    return np.dstack((mean, *values)).astype("f")


def codes(x):
    # A bin covers four gray levels or 1/12 of a log contrast unit.
    b = np.clip(x * np.array([64, 12, 12, 12], dtype="f"), 0, 63).astype("B")
    m, a, c, d = cv.split(b)
    return (a, c, d), (m, a, c)


@dataclass
class Grain:
    tables: tuple
    position: Reference

    @classmethod
    def learn(cls, patches):
        tables = [np.ones((64,) * 3, bool) for _ in range(2)]
        for patch in patches:
            for t, idx in zip(tables, codes(patch), strict=True):
                t[idx] = False
        return cls(
            tuple(distance_transform_edt(t).astype("f") for t in tables),
            Reference.learn(np.stack(patches)),
        )

    def features(self, gray):
        x = bands(gray)
        maps = [t[idx] for t, idx in zip(self.tables, codes(x), strict=True)]
        maps.append(np.linalg.norm(self.position.residual(x), axis=-1))
        return np.log1p(np.dstack([pools(m) for m in maps]))


def damage(gray, mask, rng, kind):
    """Reuse the original intensities for shuffled and flattened patches."""
    result = gray.copy()
    selected = mask > 0
    values = gray[selected]
    if kind == 0:
        result[selected] = rng.permutation(values)
    elif kind == 1:
        result[selected] = rng.choice(values)
    else:
        result[selected] = cv.blur(gray, (9, 9))[selected]
    return result


def samples(ref, images):
    rng = np.random.default_rng(42)
    rows = []
    for i, img in enumerate(images):
        small = frame(img, 160)
        _, mask = transfer(small[..., None], small[..., None], rng)
        changed = damage(
            img,
            cv.resize(mask, img.shape[::-1], interpolation=cv.INTER_NEAREST),
            rng,
            i % 3,
        )
        x = ref.features(changed).reshape(-1, 12)
        y = mask.ravel()
        ids = np.concatenate([rng.choice(np.flatnonzero(y == v), 256) for v in (0, 1)])
        rows.append(np.column_stack((x[ids], y[ids])))
    return np.vstack(rows)


def collect(root):
    paths = sorted(root.glob("train/good/*.png"))
    if len(paths) < 288:
        raise ValueError("Need 288 healthy training photos")
    colors = []
    patches = []
    imgs = []
    for i, p in enumerate(paths[:288]):
        im = read(p)
        colors.append(frame(im, 160))
        gray = cv.cvtColor(im, cv.COLOR_BGR2GRAY)
        if i < 192:
            patches.append(bands(gray))
        else:
            imgs.append(gray)
    palette = Palette.learn(colors[:192])
    grain = Grain.learn(patches)
    return (palette, grain), examples(palette, colors[192:])[0], samples(grain, imgs)


def remove_position(x):
    """Omit the four position-dependent inputs while preserving labels and network size."""
    out = x.copy()
    out[..., 8:12] = 0
    return out


def scores(im, refs, models):
    palette, grain = refs
    x = palette.features(frame(im, 160))
    z = grain.features(cv.cvtColor(im, cv.COLOR_BGR2GRAY))
    result = {"distance": np.expm1(z[..., 1])}
    for seed, (color, texture, portable, excluded) in models.items():
        result[f"shared_{seed}"] = color(x)
        result[f"grain_{seed}"] = texture(z)
        result[f"excluded_{seed}"] = excluded(z)
        result[f"portable_{seed}"] = portable(remove_position(z))
    return result


def masks(fields, limits, shape, seeds):
    out = {}
    for name, value in fields.items():
        shift = limits[name] / 2 if name == "distance" else 0
        out[name] = outline(value - shift, limits[name] - shift, shape)
    for seed in seeds:
        base = out[f"shared_{seed}"]
        for key in ("grain", "excluded", "distance", "portable"):
            other = out[key if key == "distance" else f"{key}_{seed}"]
            out[f"plus_{key}_{seed}"] = base | other
    return out


def statistics(pred, gt):
    return int(pred.sum()), int((pred & gt).sum()), int(gt.sum())


def summarize(rows, base):
    a = np.asarray(rows)
    b = np.asarray(base)
    pred, hit, total = a.T
    bad = total > 0
    scores = 200 * hit[bad] / (pred[bad] + total[bad])
    found = hit > 0
    prior = b[:, 1] > 0
    new = (found & ~prior).sum()
    lost = (prior & ~found).sum()
    alarms = (pred[~bad] > 0).sum()
    return f"hits {found.sum()} gained {new} lost {lost} alarms {alarms} mean {scores.mean():.3f} pooled {200 * hit.sum() / (pred.sum() + total.sum()):.3f}"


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
        for key, mask in masks(fields, limits, shape, models).items():
            results.setdefault(key, []).append(statistics(mask, gt))
    for group in ("logical", "structural", "combined"):
        ids = [
            i
            for i, l in enumerate(labels)
            if group == "combined" or l in ("good", group + "_anomalies")
        ]
        subset = {key: [rows[i] for i in ids] for key, rows in results.items()}
        for seed in models:
            base = subset[f"shared_{seed}"]
            for key in (
                "shared",
                "distance",
                "grain",
                "excluded",
                "portable",
                "plus_portable",
                "plus_distance",
                "plus_grain",
                "plus_excluded",
            ):
                name = key if key == "distance" else f"{key}_{seed}"
                yield f"{root.name} {key}_{seed} {group} {summarize(subset[name], base)}"


def run(roots):
    if len(roots) != 5 or len({p.resolve() for p in roots}) != 5:
        raise ValueError("Expected five different collections")
    refs, colors, grains = zip(*(collect(root) for root in roots), strict=True)
    portable = tuple(remove_position(g) for g in grains)
    shared = {s: (fit(colors, s), fit(grains, s), fit(portable, s)) for s in (42, 7)}
    for i, root in enumerate(roots):
        other = grains[:i] + grains[i + 1 :]
        models = {s: (*pair, fit(other, s)) for s, pair in shared.items()}
        yield from evaluate(root, refs[i], models)


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for line in run(list(map(Path, sys.argv[1:]))):
        print(line, flush=True)
