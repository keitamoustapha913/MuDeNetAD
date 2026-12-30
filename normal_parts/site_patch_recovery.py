"""Find new warnings by comparing each patch with a neighborhood of normal photos."""

import cv2 as cv
import numpy as np
import torch

from . import site_region_prediction as regions
from . import site_transfer_residual as tr
from .site_local_reference import neighbors


def ref_inputs(train, query):
    ids = neighbors(train, query)
    result = []
    for q, index in zip(query, ids, strict=True):
        nearby = train[index]
        delta = np.abs(nearby - q)
        err = np.linalg.norm(delta, axis=2)
        point = delta[err.argmin(0), np.arange(len(q))]
        spread = nearby.std(0).clip(3)
        result.append(
            np.concatenate([point / 10, point / spread, delta[0] / 10, spread / 10], 1)
        )
    return (
        torch.from_numpy(np.log1p(np.stack(result)).reshape(-1, 32, 32, 24))
        .permute(0, 3, 1, 2)
        .contiguous()
    )


def examples(train):
    if len(train) < 58:
        raise ValueError("Need 48 edit sources and ten reference images")
    clean = train[-48:].reshape(-1, 32, 32, 6)
    batch = np.concatenate([np.roll(clean, i, axis=0) for i in range(3)])
    altered, target = tr.edits(batch, 113)
    mixed = np.concatenate([clean, altered])
    truth = np.concatenate([np.zeros((48, 32, 32), bool), target])
    return ref_inputs(train[:-48], mixed.reshape(-1, 1024, 6)), torch.from_numpy(
        truth
    ).float()


def calibration_inputs(train):
    """Exclude the query's 48-photo block from retrieval, including at the tail."""
    end = len(train) - 48
    blocks = []
    for i in range(0, end, 48):
        bank = np.concatenate([train[:i], train[i + 48 :]])
        blocks.append(ref_inputs(bank, train[i : min(i + 48, end)]))
    return torch.cat(blocks)


POLICIES = (
    "unchanged",
    "distance",
    "classifier",
    "agreement",
    "extended",
    "extended_agreement",
    "third_agreement",
)


def proposals(logits, extra, local, m):
    """Use healthy extremes at three scales to start connected warnings."""
    raw = regions.alarms(local.reshape(-1, 32, 32), m)
    normal = tr.outlines(logits, m)
    combined = np.concatenate([extra, logits])
    n = len(extra) + m
    extended = tr.outlines(combined, n)
    flags = []
    for width in (1, 3, 7):
        values = np.stack([cv.blur(x, (width, width)) for x in combined])
        limit = np.partition(values[:n].max((1, 2)), -3)[-3]
        flags.append(values[n:] > limit)
    third = np.logical_or.reduce(flags)
    return np.stack(
        [
            raw,
            normal[:, 2],
            tr.expand(logits[m:], normal[:, 1] & raw),
            extended[:, 2],
            tr.expand(logits[m:], extended[:, 1] & raw),
            tr.expand(logits[m:], third & raw),
        ],
        1,
    )


def predict(train, query, m, local, seed):
    model = tr.fit([examples(train)], seed)
    logits = tr.score(model, ref_inputs(train, query))
    extra = tr.score(model, calibration_inputs(train))
    return proposals(logits, extra, local, m)


def combine(baseline, additional):
    """Keep the original pixel counts whenever the detector already fired."""
    return np.concatenate(
        [
            baseline[:, None],
            np.where(baseline[:, None, :1] > 0, baseline[:, None], additional),
        ],
        1,
    )


def apply(mask, proposals, policy="extended_agreement"):
    """Fill one blank native-resolution mask from a 32 by 32 classifier output."""
    index = POLICIES.index(policy)
    if index == 0 or mask.any():
        return mask
    grid = proposals[index - 1].repeat(4, 0).repeat(4, 1)
    return cv.resize(
        grid.astype("B"), mask.shape[::-1], interpolation=cv.INTER_NEAREST
    ).astype(bool)
