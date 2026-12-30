"""Infer missing material from the observed partner and learned end order."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from . import extent_sets as ext
from . import site_short_pair as short
from .data import read
from .logical_scan_check import count
from .mobile_partners import training_views
from .role_vacancy_check import GROUPS
from .site_contour_inventory import locate
from .site_end_pair import ends
from .site_inventory_evidence import align, contrast


@torch.no_grad()
def measure(rows, view, net, sizes, span):
    if not len(view[0]) or locate(rows, sizes) is not None:
        return 0.0, None
    z = net(torch.from_numpy(ends(view)[:, :, :, :12])).flatten().numpy()
    return float(contrast(view, z, span)), z


def projection(view, ids, stop, span, shape, refine=None):
    rows, start, direction, _ = view
    origin = np.median(start[ids], axis=0)
    axis = np.median(direction[ids], axis=0)
    axis /= np.linalg.norm(axis)
    length = np.median(rows[ids, 0])
    if refine is not None:
        axis = refine(origin, axis, length)
    side = axis[::-1] * [1, -1] * span / 2
    corners = [
        origin + axis * t + sg * side
        for t, sg in ((length, 1), (stop, 1), (stop, -1), (length, -1))
    ]
    mask = np.zeros(shape, "B")
    cv.fillConvexPoly(mask, np.rint(corners).astype("i"), 1)
    return mask > 0


def surplus(image, rows, view, ids, sizes, span):
    """Check that the two expected pieces are distinct from this fragment."""
    pair = locate(rows, sizes, min_levels=2)
    if pair is None:
        return None
    pieces = view[0][ids]
    center = np.median(pieces[:, 2:4], axis=0)
    centers = np.vstack([pair.mean(1), center])
    if (
        min(
            np.linalg.norm(centers[i] - centers[j]) for i, j in ((0, 1), (0, 2), (1, 2))
        )
        <= span
    ):
        return None
    return visible_piece(image, view, ids, span)


def visible_piece(image, view, ids, span):
    pieces = view[0][ids]
    center = np.median(pieces[:, 2:4], axis=0)
    length, width = np.median(pieces[:, :2], axis=0)
    axis = np.median(view[2][ids], axis=0)
    angle = float(np.degrees(np.arctan2(axis[1], axis[0])))
    box = cv.boxPoints((tuple(center), (float(length), float(max(width, span))), angle))
    region = cv.fillConvexPoly(
        np.zeros(image.shape[:2], "B"), np.rint(box).astype("i"), 1
    )
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    foreground = (gray > np.quantile(pieces[:, 5], 0.2)) & (region > 0)
    return cv.morphologyEx(
        foreground.astype("B"), cv.MORPH_CLOSE, np.ones((3, 3), "B")
    ).astype(bool)


def masks(image, rows, view, z, sizes, span, limit):
    tolerance = round(span * 0.65)
    _, ids = short.support(view, z, tolerance)
    # Both orientations of one fragment have the same midpoint.
    centers = view[0][:, 2:4]
    far = (
        np.linalg.norm(centers - np.median(centers[ids], axis=0), axis=1)
        > 0.4 * sizes.min()
    )
    other, second = short.support(view, np.where(far, z, -100), tolerance)
    support = (abs(rows[:, :1] / sizes - 1) < 0.06).sum(0)
    both = other > max(0.5 * limit, 1.0) and support.max() < 4
    shape = image.shape[:2]
    control = projection(view, ids, min(sizes), span, shape)
    stop = max(sizes) if both else sizes[support.argmin()]

    def complete(refine):
        m = projection(view, ids, stop, span, shape, refine)
        if both:
            m |= projection(view, second, stop, span, shape, refine)
        return m

    aligned = complete(align(image))
    extra = surplus(image, rows, view, ids, sizes, span)
    return control, complete(None), aligned, aligned if extra is None else extra


def collect(root):
    fit = training_views(root)
    if fit is None:
        return None
    images, sizes, n, train, examples, core, span = fit
    fragments = [short.observe(im, min(sizes)) for im in images]

    def observe(im):
        return ext.proposals(im), short.observe(im, min(sizes))

    validation = [observe(read(p)) for p in sorted(root.glob("validation/good/*.png"))]
    normals = [
        (v[0][::2], f) for v, f in zip(train, fragments, strict=True)
    ] + validation
    models = {}
    records = {
        "sizes": sizes.tolist(),
        "core": core,
        "width": span,
        "paired": n,
        "total": len(train),
    }
    for seed in (42, 7):
        model = short.learn(train, fragments, sizes, ext.learn(examples, seed), seed)
        if model is None:
            return None
        models[seed] = model
        limit = max(measure(r, f, model, sizes, span)[0] for r, f in normals)
        records[seed] = {"limit": limit, "images": {}}
    for group in GROUPS:
        for path in sorted((root / "test" / group).glob("*.png")):
            im = read(path)
            rows, fragment = observe(im)
            for seed, model in models.items():
                score, z = measure(rows, fragment, model, sizes, span)
                limit = records[seed]["limit"]
                if score <= limit:
                    continue
                options = masks(im, rows, fragment, z, sizes, span, limit)
                truth = (
                    np.zeros_like(options[0])
                    if group == "good"
                    else load_mask(root, group, path, im.shape[:2])
                )
                records[seed]["images"][group + "/" + path.stem] = [
                    score,
                    int(truth.sum()),
                    [count(m, truth)[1:] for m in options],
                ]
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(json.dumps({p.name: collect(p) for p in args.roots}, allow_nan=False))
