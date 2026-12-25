"""Compare genuine and shuffled landmark partnerships on real logical defects."""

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
from .landmark_contrast import Pairing, normalize, passes, permutation_counts, score
from .landmark_targets import correspondence


def check(root, seed, *, permutation=False):
    train = load_normals(root / "train/good")
    model = learn_landmarks(train, seed, refine=True)
    shape = train.shape[1:3]
    radius = round(getattr(model, "radius", 3) * max(shape) / 96)

    def locate(im):
        return model.locate(im)[0][:-1]

    raw = np.stack([locate(im) for im in train])
    centers = correspondence(raw).mean(0)

    def extract(im, p):
        ordered = p[linear_sum_assignment(cdist(centers, p))[1]]
        return (*observe(im, ordered, radius), ordered)

    data = [extract(im, p) for im, p in zip(train, raw, strict=True)]
    n = len(train)
    del train
    data.extend(
        extract(im, locate(im)) for im in load_normals(root / "validation/good")
    )
    m = len(data) - n
    paths = [
        p
        for group in ("good", "logical_anomalies")
        for p in sorted((root / "test" / group).glob("*.png"))
    ]
    for path in paths:
        im = read(path)
        data.append(extract(im, locate(im)))
    patches, contexts, points = map(np.stack, zip(*data, strict=True))
    local = torch.from_numpy(features(patches))
    context = torch.from_numpy(contexts)
    x, u = normalize(local[:n], local[n:], 10)
    y, v = normalize(context[:n], context[n:], 1)
    result = {}
    for mode in ("paired", "shuffled"):
        net = Pairing.fit(x, y, seed, shuffled=mode == "shuffled")
        gain, flags = score(net, (u[:m], v[:m]), (u[m:], v[m:]))
        if permutation:
            with torch.no_grad():
                counts = permutation_counts(net(u[:m], v[:m]))
            flags &= passes(counts).numpy()[None, :]
        rows = {}
        for path, pts, keep in zip(paths, points[n + m :], flags, strict=True):
            if not keep.any():
                continue
            mask = np.zeros(shape, bool)
            for a, b in np.rint(pts[keep]).astype(int):
                mask[
                    max(0, b - radius) : b + radius, max(0, a - radius) : a + radius
                ] = True
            group = path.parent.name
            truth = (
                load_mask(root, group, path, shape)
                if group != "good"
                else np.zeros(shape, bool)
            )
            rows[group + "/" + path.stem] = [
                int(truth.sum()),
                int((truth & mask).sum()),
                int(mask.sum()),
            ]
        result[mode] = {"gain": gain, "images": rows}
        if permutation:
            result[mode]["counts"] = counts.tolist()
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int)
    parser.add_argument("roots", nargs="+", type=Path)
    parser.add_argument("--permutation", action="store_true")
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(
        json.dumps(
            {
                r.name: check(r, args.seed, permutation=args.permutation)
                for r in args.roots
            },
            allow_nan=False,
            separators=(",", ":"),
        )
    )
