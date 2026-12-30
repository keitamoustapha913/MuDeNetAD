"""Compare fixed and tracked crops for prediction from the remaining members."""

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from torch import nn
from torch.nn import functional as F

from localization_metrics import load_mask

from . import site_grid_resolution as gr
from . import site_region_prediction as regions
from . import site_set_completion as sets
from . import site_transfer_residual as tr
from .site_set_completion_check import report


def measure(group, im):
    _, labels, ids = group.regions(im)
    stats = []
    for i in ids:
        y, x = np.where(labels == i)
        stats.append(
            [
                x.mean() / 2,
                y.mean() * 2 / 3,
                np.ptp(x) / 2,
                np.ptp(y) * 2 / 3,
                len(y) / 3,
            ]
        )
    return np.asarray(stats, dtype="f").reshape(-1, 5)


def arrange(train, k):
    full = np.stack([a for a in train if len(a) == k])
    ref = full[0]
    for _ in range(5):
        ordered = []
        for a in full:
            _, idx = linear_sum_assignment(((ref[:, None, :2] - a[:, :2]) ** 2).sum(2))
            ordered.append(a[idx])
        ref = np.median(ordered, axis=0)
    return ref


def locate(ref, a):
    out = ref.copy()
    out[:, 4] = 0
    if len(a):
        rows, idx = linear_sum_assignment(((ref[:, None, :2] - a[:, :2]) ** 2).sum(2))
        out[rows] = a[idx]
    return out


def layout(train, validation, test):
    group = sets.discover(train)
    if group is None:
        raise ValueError("No recurring set discovered")
    observed = [
        measure(group, im) for images in (train, validation, test) for im in images
    ]
    ref = arrange(observed[: len(train)], group.count)
    return ref, np.stack([locate(ref, a) for a in observed])


def patches(images, ref, centers):
    side = np.maximum(4, np.rint(ref[:, 2:4])).astype(int)
    out = np.empty((*centers.shape[:2], 8, 8, 3), "f")
    for i, im in enumerate(images):
        for j, (x, y) in enumerate(centers[i]):
            crop = cv.getRectSubPix(im, tuple(side[j]), (float(x), float(y)))
            out[i, j] = cv.resize(crop, (8, 8), interpolation=cv.INTER_AREA)
    return out.reshape(len(images), len(ref), -1)


@torch.random.fork_rng(devices=[])
def model_regions(x, n, seed, steps=180):
    torch.manual_seed(seed)
    avg = x[:n].mean(0)
    scale = x[:n].std(0).clip(3)
    z = torch.from_numpy((x - avg) / scale)
    k, d = x.shape[1:]
    encoder = nn.Sequential(nn.Linear(d, 32), nn.SiLU(), nn.Linear(32, 16))
    weights = nn.Parameter(torch.randn(k, 16, d) * 0.02)
    opt = torch.optim.AdamW([weights, *encoder.parameters()], lr=0.005)

    def forward(data):
        code = encoder(data.clamp(-4, 4))
        ctx = (code.sum(1, keepdim=True) - code) / np.sqrt(k - 1).item()
        return torch.einsum("bki,kid->bkd", ctx, weights)

    for _ in range(steps):
        ids = torch.randint(n, (32,))
        loss = F.smooth_l1_loss(forward(z[ids]), z[ids])
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        return z[n:].numpy(), forward(z[n:]).numpy()


def project_move(ref, centers, warnings):
    out = np.zeros((len(centers), 128, 128), "B")
    side = np.maximum(4, np.rint(ref[:, 2:4])).astype(int)
    for i, j in zip(*np.where(warnings.any((2, 3))), strict=True):
        w, h = side[j]
        x, y = np.rint(centers[i, j] - (side[j] - 1) / 2).astype(int)
        x0, y0 = max(x, 0), max(y, 0)
        x1, y1 = min(x + w, 128), min(y + h, 128)
        crop = cv.resize(
            warnings[i, j].astype("B"), (w, h), interpolation=cv.INTER_NEAREST
        )
        out[i, y0:y1, x0:x1] |= crop[y0 - y : y1 - y, x0 - x : x1 - x]
    return out.astype(bool)


def warnings(err, n, per_member=False):
    energy = np.linalg.norm(err.reshape(*err.shape[:2], 8, 8, 3), axis=-1)
    agg = energy.mean((2, 3))
    if per_member:
        local = energy / energy[:n].max((0, 2, 3)).clip(0.001)[None, :, None, None]
        entire = agg / agg[:n].max(0).clip(0.001)
    else:
        local = energy / energy[:n].max().clip(0.001)
        entire = agg / agg[:n].max().clip(0.001)
    normed = np.maximum(local, entire[:, :, None, None])[n:]
    return tr.expand(
        (normed - 0.5).reshape(-1, 8, 8), (normed > 1).reshape(-1, 8, 8)
    ).reshape(normed.shape)


def missing(ref, boxes, n, m):
    absent = boxes[:, :, 4] == 0
    check = absent[n + m :] & ~absent[n : n + m].any(0)
    return project_move(
        ref,
        boxes[n + m :, :, :2],
        np.broadcast_to(check[:, :, None, None], (*check.shape, 8, 8)),
    )


def compare(images, ref, boxes, n, m, seed):
    opts = []
    errors = []
    for centers in (
        np.broadcast_to(ref[:, :2], boxes[:, :, :2].shape),
        boxes[:, :, :2],
    ):
        x = patches(images, ref, centers)
        z, pred = model_regions(x, n, seed)
        for err in (z, z - pred):
            errors.append((err[:m] ** 2).mean())
            opts.append(project_move(ref, centers[n + m :], warnings(err, m)))
        opts.append(project_move(ref, centers[n + m :], warnings(z - pred, m, True)))
    blank = missing(ref, boxes, n, m)
    opts.extend([blank, opts[4] | blank])
    return np.stack(opts, 1), np.array(errors)


def coverage(ref, centers, truth, shape):
    """Best possible overlap if every annotated pixel inside any crop is found."""
    support = project_move(ref, centers, np.ones((*centers.shape[:2], 8, 8), bool))
    rows = gr.compare_masks(support[:, None], truth, shape)[:, 0]
    return np.column_stack(
        [rows[:, 2] > 0, 2 * rows[:, 2] / (rows[:, 1] + rows[:, 2]).clip(1)]
    )


def fill_empty(base, alternatives):
    if alternatives.shape[:1] + alternatives.shape[2:] != base.shape:
        raise ValueError("Incompatible mask shapes")
    return np.where(base.any((1, 2))[:, None, None, None], base[:, None], alternatives)


def broader(images, ref, boxes, n, m, seed):
    gap = np.quantile(np.abs(boxes[:n, :, :2] - ref[:, :2]), 0.95, axis=0)
    centers = boxes[:, :, :2]
    opts = []
    for side in [ref[:, 2:4] + 2 * gap, ref[:, 2:4] * 2]:
        wide = ref.copy()
        wide[:, 2:4] = np.minimum(128, side)
        z, pred = model_regions(patches(images, wide, centers), n, seed)
        opts.append(project_move(wide, centers[n + m :], warnings(z - pred, m)))
    return np.stack(opts, 1)


def combine(images, ref, boxes, n, m, seed, labels, maps):
    cells = regions.cell_features(images)
    z, pred = regions.territory_fit(cells[:n], cells[n:], labels, seed)
    score = np.linalg.norm(z - pred, axis=2).reshape(len(z), 32, 32)
    base = regions.alarms(score, m).repeat(4, 1).repeat(4, 2)
    wide = broader(images, ref, boxes, n, m, seed)
    alternatives = np.concatenate([maps[:, [1, 4, 6, 7]], wide, wide | maps[:, 7:8]], 1)
    return np.concatenate([base[:, None], fill_empty(base, alternatives)], 1)


def distributions(x):
    """Preserve the amount of each color without requiring an exact position."""
    pixels = x.reshape(*x.shape[:2], 64, 3)
    channels = np.stack(
        [
            pixels.mean(3),
            np.ptp(pixels, axis=3) * 4,
            (pixels[:, :, :, 2] - pixels[:, :, :, 0]) * 4,
        ],
        3,
    )
    return tuple(np.sort(a, axis=2).reshape(x.shape) for a in (pixels, channels))


def distribution_masks(images, ref, boxes, n, m, seed):
    centers = boxes[:, :, :2]
    x = patches(images, ref, centers)
    opts = []
    for data in (x, *distributions(x)):
        z, pred = model_regions(data, n, seed)
        for err in (z, z - pred):
            score = np.linalg.norm(err, axis=-1)
            flags = score[m:] > score[:m].max()
            mask = np.broadcast_to(flags[:, :, None, None], (*flags.shape, 8, 8))
            opts.append(project_move(ref, centers[n + m :], mask))
    return np.stack(opts, 1)


def run(roots, combined=False, colors=False):
    totals = {42: [], 7: []}
    categories = []
    bounds = []
    for root in roots:
        train, val, test = gr.read_grids(root)
        ref, boxes = layout(train, val, test)
        paths = sorted(root.glob("test/*/*.png"))
        shape = gr.read(paths[0]).shape[:2]
        names = [p.parent.name for p in paths]
        categories.extend(names)
        truth = [
            None
            if p.parent.name == "good"
            else load_mask(root, p.parent.name, p, shape)
            for p in paths
        ]
        centers = boxes[-len(paths) :, :, :2]
        bounds.append(
            np.stack(
                [
                    coverage(ref, c, truth, shape)
                    for c in (np.broadcast_to(ref[:, :2], centers.shape), centers)
                ],
                1,
            )
        )
        images = np.concatenate([train, val, test])
        if combined:
            labels = regions.partition(regions.proposals(train))
        for seed, rows in totals.items():
            maps, errors = compare(
                images,
                ref,
                boxes,
                len(train),
                len(val),
                seed,
            )
            print(
                root.name,
                seed,
                "members",
                len(ref),
                "validation errors",
                np.round(errors, 4),
                flush=True,
            )
            if combined:
                maps = combine(
                    images, ref, boxes, len(train), len(val), seed, labels, maps
                )
            if colors:
                fallback = distribution_masks(
                    images, ref, boxes, len(train), len(val), seed
                )
                base = maps[:, 4 if combined else 7]
                maps = np.concatenate([base[:, None], fill_empty(base, fallback)], 1)
            counts = gr.compare_masks(maps, truth, shape)
            rows.append(counts)
            report(f"{root.name} {seed}", counts, names)
    for kind in ("logical_anomalies", "structural_anomalies"):
        c = np.concatenate(bounds)[np.array(categories) == kind]
        if len(c):
            print(
                kind,
                "reachable photos and mean Dice ceiling",
                c[:, :, 0].sum(0),
                (100 * c[:, :, 1].mean(0)).round(2),
            )
    for seed, rows in totals.items():
        report(f"all {seed}", np.concatenate(rows), categories)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    torch.set_num_threads(1)
    cv.setNumThreads(1)
    parser.add_argument(
        "--combined",
        action="store_true",
        help="Compare fallback masks when the full-image prediction is empty",
    )
    parser.add_argument(
        "--colors",
        action="store_true",
        help="Compare whole-crop alarms with sorted feature distributions on empty predictions",
    )
    args = parser.parse_args()
    run(args.roots, args.combined, args.colors)
