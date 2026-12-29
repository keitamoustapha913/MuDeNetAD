"""Replace hand-assigned length intervals while keeping the observed parts fixed."""

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from . import extent_dense, extent_mass
from . import site_span_edit as edit
from .site_mass_geometry_check import summarize
from .site_span_partner import Span


def train_masks(validation, records, seed, *, trim=False):
    pairs = np.stack([r[1][:2] for r in validation])
    if trim:
        ordered = np.sort(pairs, 1)
        deviation = abs(ordered - np.median(ordered, axis=0))
        mad = np.median(deviation, axis=0).clip(1)
        pairs = pairs[np.all(deviation <= 4 * mad, axis=1)]
    query = np.stack([r[1][:2] for r in records])
    width = validation[0][2].shape[2]
    return {
        label: edit.scores(edit.fit(pairs, width, seed, context=context), query)
        for label, context in (("local", False), ("context", True))
    }


def compare(
    model, span, images, truth, prior, validation, records, seed, *, trim=False
):
    predictions = train_masks(validation, records, seed, trim=trim)
    result = {"rule": []}
    for key in predictions:
        for level in (0.25, 0.35, 0.5):
            result[key, level] = []
    for i, (r, im, target, row) in enumerate(
        zip(records, images, truth, prior, strict=True)
    ):
        good, logical, area, annotated, _ = row
        if area:
            for rows in result.values():
                rows.append(row)
            continue
        missing = r[0][1] < span.weak and extent_mass.mass(span.material, im) < span.low
        fixed = (
            model.boundary
            if missing
            else extent_dense.outline(target.shape, r, span.limits, span.dense[-1])
        )
        for name, rows in result.items():
            mask = fixed
            if name != "rule" and not missing and r[0][2] <= span.limits[2]:
                key, level = name
                mask = edit.outline(
                    target.shape,
                    r[2],
                    predictions[key][i] > level,
                    span.dense[-1][-1],
                    int(np.mean(span.limits[0])),
                )
            rows.append((good, logical, mask.sum(), annotated, (mask & target).sum()))
    for key, rows in result.items():
        print(seed, key, summarize(rows), flush=True)
    return result


def extend(model, train, val, test, truth, prior, seed, *, trim=False):
    span = Span.learn(train, val, seed)
    return with_span(model, span, val, test, truth, prior, seed, trim=trim)


def with_span(model, span, val, test, truth, prior, seed, *, trim=False):
    if span is None:
        return None
    validation = [extent_dense.observe(im, span.dense) for im in val]
    records = [extent_dense.observe(im, span.dense) for im in test]
    return compare(
        model, span, test, truth, prior, validation, records, seed, trim=trim
    )


if __name__ == "__main__":
    from .site_set_edit_check import check

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    parser.add_argument("--trim", action="store_true")
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for root in args.roots:
        check(root, spans=True, trim=args.trim)
