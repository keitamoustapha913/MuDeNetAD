"""Measure exposure sensitivity at fixed landmarks and train independent view gains."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from localization_metrics import load_mask

from .area_landmarks import learn_landmarks
from .context_views import features, observe
from .data import load_normals, read
from .landmark_contrast import Pairing, evidence, passes, permutation_counts
from .landmark_targets import correspondence


def views(im, p, radius, gain):
    return [
        observe(im if a == 1 else cv.convertScaleAbs(im, alpha=a), p, radius)
        for a in (1, 1 - gain, 1 + gain)
    ]


def standardize(data, n, floor, augment):
    ref = data[:n] if augment else data[:n, :1]
    ref = ref.flatten(0, 1)
    return (data - ref.mean(0)) / ref.std(0).clamp_min(floor)


@torch.no_grad()
def decisions(net, x, y, n, m):
    val = net(x[n : n + m, 0], y[n : n + m, 0])
    active, gain = evidence(val)
    counts = permutation_counts(val)
    active &= passes(counts)
    cutoff = val.diagonal(dim1=1, dim2=2).amin(1)

    def predict(i):
        s = net(x[n + m :, i], y[n + m :, i]).diagonal(dim1=1, dim2=2)
        return (s < cutoff[:, None]).T.numpy()

    return (
        {"counts": counts.tolist(), "gain": gain.tolist()},
        active.numpy(),
        [predict(i) for i in range(3)],
    )


REPEATS = (13, 29, 71, 101, 137)


def check(root, seed, *, repeat=False):
    train = load_normals(root / "train/good")
    model = learn_landmarks(train, seed, refine=True)
    shape = train.shape[1:3]
    radius = round(getattr(model, "radius", 3) * max(shape) / 96)

    def locate(im):
        return model.locate(im)[0][:-1]

    raw = np.stack([locate(im) for im in train])
    centers = correspondence(raw).mean(0)

    def extract(im, p, gain):
        ordered = p[linear_sum_assignment(cdist(centers, p))[1]]
        patches, contexts = map(
            np.stack, zip(*views(im, ordered, radius, gain), strict=True)
        )
        return patches, contexts, ordered

    data = [extract(im, p, 0.1) for im, p in zip(train, raw, strict=True)]
    n = len(train)
    del train
    data.extend(
        extract(im, locate(im), 0.05) for im in load_normals(root / "validation/good")
    )
    m = len(data) - n
    paths = [
        p
        for group in ("good", "logical_anomalies")
        for p in sorted((root / "test" / group).glob("*.png"))
    ]
    for path in paths:
        im = read(path)
        data.append(extract(im, locate(im), 0.05))
    patches, contexts, pts = map(np.stack, zip(*data, strict=True))
    local = torch.from_numpy(
        features(patches.reshape(-1, *patches.shape[2:]))
    ).unflatten(0, (len(data), 3))
    context = torch.from_numpy(contexts)

    def evaluate(trial, mode):
        aug = mode in ("augmented", "shuffled", "coupled")
        x = standardize(local, n, 10, mode != "original")
        y = standardize(context, n, 1, mode != "original")
        net = Pairing.fit(
            x[:n] if aug else x[:n, 0].contiguous(),
            y[:n] if aug else y[:n, 0].contiguous(),
            trial,
            shuffled=mode == "shuffled",
            coupled=mode == "coupled",
        )
        info, active, flags = decisions(net, x, y, n, m)
        rows = {}
        for path, points, normal, dark, bright in zip(
            paths, pts[n + m :], *flags, strict=True
        ):
            group = path.parent.name
            key = group + "/" + path.stem
            selected = normal & active
            if (normal | dark | bright).any():
                rows[key] = [np.flatnonzero(f).tolist() for f in (normal, dark, bright)]
            if selected.any():
                mask = np.zeros(shape, bool)
                for a, b in np.rint(points[selected]).astype(int):
                    mask[
                        max(0, b - radius) : b + radius, max(0, a - radius) : a + radius
                    ] = True
                truth = (
                    load_mask(root, group, path, shape)
                    if group != "good"
                    else np.zeros(shape, bool)
                )
                rows[key].append(
                    [int(truth.sum()), int((truth & mask).sum()), int(mask.sum())]
                )
        return {**info, "rows": rows}

    if repeat:
        return {
            str(trial): {
                mode: evaluate(trial, mode)
                for mode in ("original", "normalized", "coupled", "augmented")
            }
            for trial in REPEATS
        }
    return {
        mode: evaluate(seed, mode) for mode in ("original", "augmented", "shuffled")
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int)
    parser.add_argument("roots", nargs="+", type=Path)
    parser.add_argument("--repeat", action="store_true")
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(
        json.dumps(
            {r.name: check(r, args.seed, repeat=args.repeat) for r in args.roots},
            allow_nan=False,
            separators=(",", ":"),
        )
    )
