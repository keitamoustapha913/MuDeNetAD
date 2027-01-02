"""Measure missed defects at each decision stage on the original evaluation grid."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import read
from .shared_texture_consistency_report import summary
from .shared_witness import Witness, decide, heat, sample


def counts(truth, side):
    index = cv.resize(
        np.arange(side * side, dtype=np.int32).reshape(side, side),
        truth.shape[::-1],
        interpolation=cv.INTER_NEAREST,
    )

    def histogram(i):
        return np.bincount(i, minlength=side * side).reshape(side, side)

    return histogram(index[truth]), histogram(index.ravel())


def dataset(root):
    train, valid, test = [
        sorted(root.glob(p + "/*.png"))
        for p in ("train/good", "validation/good", "test/*")
    ]

    def batch(paths):
        return torch.stack([sample(read(p)) for p in paths])

    features = []
    actual = []
    area = []
    labels = []
    for path in test:
        image = read(path)
        features.append(sample(image))
        shape = image.shape[:2]
        label = path.parent.name
        truth = (
            load_mask(root, label, path, shape)
            if label != "good"
            else np.zeros(shape, bool)
        )
        h, a = counts(truth.astype(bool), 24)
        actual.append(h)
        area.append(a)
        labels.append(label)
    return (
        batch(train),
        batch(valid),
        torch.stack(features),
        np.stack(actual),
        np.stack(area),
        np.array(labels),
    )


def audit(score, proposal, mask, actual):
    n = len(actual)
    touches = actual.reshape(n, -1) > 0
    peak = touches[np.arange(n), score.reshape(n, -1).argmax(1)]
    offered = (touches & proposal.reshape(n, -1)).any(1)
    hit = (touches & mask.reshape(n, -1)).any(1)
    return np.stack([peak, offered, hit, peak & ~hit, offered & ~hit, ~offered], 1)


def results(name, values, actual, area, labels):
    rows = {}
    lines = []
    for key, (score, proposal, mask) in values.items():
        score, proposal, mask = map(np.asarray, (score, proposal, mask))
        data = audit(score, proposal, mask, actual)
        for label in ("logical_anomalies", "structural_anomalies"):
            group = data[labels == label]
            lines.append(f"{name} {key} {label} " + " ".join(map(str, group.sum(0))))
        rows[key] = list(
            zip(
                labels,
                actual.sum((1, 2)),
                (actual * mask).sum((1, 2)),
                (area * mask).sum((1, 2)),
            )
        )
    return list(summary(name, rows)) + lines


def original(v, q):
    scale = v.mean(0).clamp_min(0.1)
    score = q / scale
    limit = (v / scale).flatten(1).amax(1).quantile(0.95)
    return score, score > (limit * 0.25).clamp_min(1), decide(v, q)


def whiten(train, query):
    # Estimate interactions between signed residual channels at each site.
    center = train.mean(0)
    x = (train - center).permute(2, 1, 0)
    cov = x @ x.transpose(1, 2) / (len(train) - 1)
    factor = torch.linalg.cholesky(cov + 0.05 * torch.eye(train.shape[1]))
    z = (query - center).permute(2, 1, 0)
    return torch.linalg.solve_triangular(factor, z, upper=False).permute(2, 1, 0)


def regional(v, q, *, held_out=False):
    if held_out:
        return split_regional(v, q)
    score, ref_scores = region_scores(v, q)
    return threshold_region(score, ref_scores)


def region_scores(v, q):
    # Compare many moderate surprises against a single extreme one.
    scale = v.mean(0).clamp_min(0.1)

    def evidence(x):
        return torch.stack(
            [
                torch.nn.functional.avg_pool2d(
                    (x / scale).log1p()[:, None], k, 1, k // 2, count_include_pad=False
                )[:, 0]
                for k in (1, 3, 7)
            ],
            1,
        )

    ref = evidence(v)
    query = evidence(q)
    center = ref.mean(0)
    sd = ref.std(0).clamp_min(0.15)

    def scores(x):
        return ((x - center) / sd).amax(1)

    return scores(query), scores(ref)


def split_regional(v, q):
    # Use alternate validation photos as a reference and hold the others
    # out entirely for the alarm limit. No score helps set its own scale.
    ref, holdout = v[::2], v[1::2]
    all_scores, _ = region_scores(ref, torch.cat([holdout, q]))
    return threshold_region(all_scores[len(holdout) :], all_scores[: len(holdout)])


def threshold_region(score, calibration):
    limit = calibration.flatten(1).amax(1).quantile(0.95)
    alarm = score.flatten(1).amax(1) > limit
    proposal = score > limit * 0.5
    return score, proposal, proposal & alarm[:, None, None]


def evaluate(root, data):
    t, v, q, actual, area, labels = data
    archive = Path("shared_witness_results.txt").read_text().splitlines()
    for seed in (42, 7):
        model = Witness(t, seed)
        valid = model.errors(v)
        parts = [model.errors(x) for x in q.split(32)]
        values = {}
        for key, e in valid.items():
            query = torch.cat([part[key] for part in parts])
            values[key] = original(heat(e), heat(query))
        fit = model.errors(t.chunk(2)[1])
        for key in ("local", "learned"):
            e = valid[key]
            query = torch.cat([part[key] for part in parts])
            values[key + "_regional"] = regional(heat(e), heat(query))
            z = whiten(fit[key], torch.cat([e, query]))
            hv, hq = heat(z).split([len(e), len(query)])
            values[key + "_white"] = original(hv, hq)
            values[key + "_both"] = regional(hv, hq)
            values[key + "_split"] = regional(hv, hq, held_out=True)
        prefix = f"{root.name} net{seed}"
        lines = results(prefix, values, actual, area, labels)
        for line in lines[:3]:
            if line not in archive:
                raise ValueError(f"Original benchmark changed: {line}")
        print(*lines, sep="\n", flush=True)


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for root in map(Path, sys.argv[1:]):
        evaluate(root, dataset(root))
