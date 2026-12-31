"""Estimate the visible path extent and typical bend from healthy attachments."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from . import path_quantiles as pq
from . import row_partner as rp
from . import texture_partner as tp
from .data import read
from .logical_scan_check import count

METHODS = ("control", "edge", "centered", "both")


def edge_position(views):
    # The aligned horizontal axis points from the support toward the gap.
    profile = np.mean([a[0][44:56].mean(0) for a in views], axis=0)
    mid = len(profile) // 2
    drop = -np.diff(profile[mid:])
    if drop.max() <= 0:
        return None
    return float(drop.argmax() + 0.5)


def between(shape, views, edge):
    y, x = np.indices(shape)
    mask = np.ones(shape, bool)
    for _, _, o, u, _ in views:
        mask &= (x - o[0]) * u[0] + (y - o[1]) * u[1] > edge
    return mask


def learn(root, support_seed=42):
    data = tp.prepare(root, support_seed)
    if data is None:
        return None
    turn, _, examples, params, samples, extract = data
    aligned = [v for *_, v in examples]
    edge = edge_position([a for vs in aligned for a in vs])
    obs = [tp.observation(c, path, vs) for _, c, path, vs in examples]
    mapping = tp.association(samples, obs)
    if edge is None or not mapping:
        return None
    interval = rp.opening(samples, obs, aligned, params)
    deviations = np.stack([rp.drift(p, o) for p, o in zip(samples, obs, strict=True)])
    bias = deviations.mean(0)
    radius = float(np.median([o[2].sum(0).mean() for o in obs])) / 2
    sizes = np.array([len(p[0][0]) for p in samples])
    rows = np.array([rp.targets(p, o)[0] for p, o in zip(samples, obs, strict=True)])

    def parse(im):
        small, c, path, vs = extract(np.rot90(im, turn))
        o = tp.observation(c, path, vs)
        if o is None:
            return None
        p = rp.parts(small, vs, params)
        return (p, o, vs, small.shape[:2]) if p else None

    healthy = samples + [
        e[0]
        for path in sorted(root.glob("validation/good/*.png"))
        if (e := parse(read(path)))
    ]
    models = {}
    for seed in (42, 7):
        net = rp.fit(samples, obs, seed)
        scores = [rp.predict(net, p) for p in healthy]
        second = max(map(tp.runner_up, scores))
        limit = max(
            [0.0] + [r[0] for score in scores if (r := rp.conflict(score, mapping))]
        )
        models[str(seed)] = (
            net,
            second,
            limit,
            pq.fit(sizes, rows, deviations, seed),
            pq.fit(sizes, rows, deviations - bias, seed),
        )

    def predict(im):
        result = {}
        parsed = parse(im)
        if parsed is None:
            return result
        p, o, vs, shape = parsed
        n = len(p[0][0])
        for seed, (net, second, limit, original, centered) in models.items():
            scores = rp.predict(net, p)
            r = rp.conflict(scores, mapping)
            if not r or r[0] <= limit or tp.runner_up(scores) > second:
                continue
            paths = r[1]
            extra = (
                rp.ports(vs, p, paths, interval, params[0])
                if interval
                else np.zeros(shape, bool)
            )
            gap = between(shape, vs, edge)
            masks = []
            for model, offset in ((original, 0), (centered, bias)):
                bounds = [
                    pq.limits(model, n, i) + offset + np.array([[-radius], [radius]])
                    for i, _ in paths
                ]
                path = pq.outline(o, p, paths, bounds)
                for region in (path, path & gap):
                    masks.append(
                        cv.resize(
                            np.uint8(np.rot90(region | extra, -turn)),
                            im.shape[1::-1],
                            interpolation=cv.INTER_NEAREST,
                        )
                        > 0
                    )
            result[seed] = dict(zip(METHODS, masks, strict=True))
        return result

    return {"edge": edge, "bias": bias.tolist()}, predict


def collect(root, support_seed):
    model = learn(root, support_seed)
    if model is None:
        return None
    record, predict = model
    record.update({"42": {}, "7": {}})
    for group in rp.GROUPS:
        for path in sorted((root / "test" / group).glob("*.png")):
            im = read(path)
            outputs = predict(im)
            if not outputs:
                continue
            truth = (
                np.zeros(im.shape[:2], bool)
                if group == "good"
                else load_mask(root, group, path, im.shape[:2])
            )
            for seed, masks in outputs.items():
                record[seed][group + "/" + path.stem] = {
                    k: count(m, truth)[1:] for k, m in masks.items()
                }
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    parser.add_argument("--support-seed", type=int, default=42)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(
        json.dumps(
            {r.name: collect(r, args.support_seed) for r in args.roots},
            separators=(",", ":"),
            allow_nan=False,
        )
    )
