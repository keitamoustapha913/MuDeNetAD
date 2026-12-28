"""Predict a missing footprint and distinguish local from scene-wide changes."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn

from . import (
    reciprocal_gap,
    reciprocal_gray,
    reciprocal_notch,
    reciprocal_origin,
    reciprocal_scale,
    reciprocal_section,
    reciprocal_socket,
    reciprocal_surface,
    reciprocal_tilt,
    reciprocal_verify,
)


def brightness(grid):
    return np.stack([cv.blur(im.max(2), (3, 3)) for im in grid])


def otsu(values):
    return cv.threshold(values.reshape(-1, 1), 0, 1, cv.THRESH_OTSU)[0]


def footprints(light, cut):
    """Orient both half views from the outside inward."""
    masks = []
    half = light.shape[2] // 2
    for image in light:
        pair = []
        for side in (image[:, :half], image[:, ::-1][:, :half]):
            bw = cv.morphologyEx(
                np.uint8(side > cut), cv.MORPH_OPEN, np.ones((5, 5), "uint8")
            )
            count, lab, stats, _ = cv.connectedComponentsWithStats(bw)
            pair.append(lab == 1 + stats[1:, 4].argmax() if count > 1 else bw > 0)
        masks.append(pair)
    return np.array(masks)


def describe(masks):
    area = masks.sum((2, 3))
    y, x = np.indices(masks.shape[2:])
    return np.stack(
        [
            area,
            (masks * x).sum((2, 3)) / area.clip(1),
            (masks * y).sum((2, 3)) / area.clip(1),
            masks.any(2).sum(2),
            masks.any(3).sum(2),
        ],
        2,
    ).astype("f")


@dataclass
class Partner:
    net: nn.Module
    mean: np.ndarray
    scale: np.ndarray
    shape: tuple

    def inputs(self, features):
        return torch.tensor((features - self.mean) / self.scale).flip(1)

    @torch.no_grad()
    def predict(self, features):
        return (
            self.net(self.inputs(features))
            .sigmoid()
            .numpy()
            .reshape(len(features), 2, *self.shape)
        )


def learn(masks, seed, steps=120):
    features = describe(masks > 0.5)
    y = torch.tensor(masks.reshape(len(masks), 2, -1), dtype=torch.float32)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = nn.Sequential(
            nn.Linear(5, 32),
            nn.SiLU(),
            nn.Linear(32, 32),
            nn.SiLU(),
            nn.Linear(32, y.size(-1)),
        )
        model = Partner(
            net, features.mean((0, 1)), features.std((0, 1)).clip(1), masks.shape[2:]
        )
        x = model.inputs(features)
        opt = torch.optim.AdamW(net.parameters(), lr=0.01)
        for _ in range(steps):
            loss = nn.functional.binary_cross_entropy_with_logits(net(x), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
        return model


def between(grid, masks):
    w = grid.shape[2]
    cols = masks.any(2)
    ends = cols.shape[2] - cols[:, :, ::-1].argmax(2)
    x = np.arange(w)
    gap = (x >= ends[:, 0, None, None]) & (x < (w - ends[:, 1, None, None]))
    return np.broadcast_to(gap, grid.shape[:3]), grid.max(3) - grid.min(3)


def relative(features, shape):
    y, x = np.indices(shape)
    a = features[:, :, 1]
    u = (
        (x - a[:, 0, None, None]) / (shape[1] - 1 - a.sum(1)[:, None, None]).clip(1)
    ).clip(0, 1)

    def interpolate(v):
        return v[:, 0, None, None] * (1 - u) + v[:, 1, None, None] * u

    return (y - interpolate(features[:, :, 2])) / interpolate(features[:, :, 4]).clip(1)


def coverage(gap, color, cut):
    return np.stack(
        [
            ((color > k) & gap).sum((1, 2)) / gap.sum((1, 2)).clip(1)
            for k in (cut, cut / 2)
        ],
        1,
    )


def interruptions(gap, color, cut, n, k):
    """Continue the observed trace across gaps longer than any healthy gap."""
    weight = np.where(gap, np.maximum(color.astype("f") - cut / 2, 0), 0)
    mass = weight.sum(1)
    y = np.arange(weight.shape[1])
    center = (weight * y[None, :, None]).sum(1) / mass.clip(1)
    missing = gap.any(1) & (mass == 0)
    x = np.arange(mass.shape[1])
    runs = x - np.maximum.accumulate(np.where(missing, -1, x), axis=1)
    limit = runs[:k].max()
    widths = (weight[:n] > 0).sum(1)
    out = np.zeros_like(gap[k:])
    if not widths.any():
        return out
    width = np.median(widths[widths > 0])
    for i in np.flatnonzero(runs[k:].max(1) > limit) + k:
        right = runs[i].argmax() + 1
        left = right - runs[i].max()
        valid = np.flatnonzero(mass[i] > 0)
        if not len(valid) or left <= valid[0] or right > valid[-1]:
            continue
        path = np.interp(x[left:right], valid, center[i, valid])
        out[i - k, :, left:right] = np.abs(y[:, None] - path) <= width / 2
    return out


def refine(train, val, photos, axis, seed, prior, alerts, *, native=None):
    coarse = train, val, photos
    if axis:
        train, val, photos, prior = [
            a.swapaxes(1, 2) for a in (train, val, photos, prior)
        ]
    grid = np.concatenate([train, val, photos])
    n, k = len(train), len(train) + len(val)
    light = brightness(grid)
    masks = footprints(light, otsu(light[:n]))
    feat = describe(masks)
    gap, color = between(grid, masks)
    if not gap[:n].any() or not masks[:n].any():
        return {}
    cut = otsu(color[:n][gap[:n]])
    active = gap & (color > cut)
    if not active[:n].any():
        return {}
    offset = relative(feat, grid.shape[1:3])
    lo, hi = np.percentile(offset[:n][active[:n]], [1, 99])
    rate = coverage(gap, color, cut)
    present = feat[k:, :, 0] >= feat[:k, :, 0].min()
    shifted = (feat[k:, :, 1] > feat[:k, :, 1].max()).all(1)
    local = present.any(1) & ~shifted
    both = present.all(1) & local
    empty = both & (rate[k:] < rate[:k].min(0)).all(1)
    crowded = both & (rate[k:] > rate[:k].max(0)).all(1)
    breaks = interruptions(gap, color, cut, n, k)
    partial = both & ~empty & ~crowded & breaks.any((1, 2))
    model = learn(masks[:n], seed)
    results = {}
    for name, prediction in [
        ("average", masks[:n].mean(0)),
        ("partner", model.predict(feat[k:])),
    ]:
        out = prior.copy()
        fill = np.where(present[:, :, None, None], masks[k:], prediction)
        fill *= (~present | both[:, None])[:, :, None, None]
        mid = out.shape[2] // 2
        use = local & alerts
        out[use] = 0
        out[use, :, :mid] = fill[use, 0]
        out[use, :, -mid:] = fill[use, 1, :, ::-1]
        for mode in ("parts", "span"):
            if mode == "span":
                out[empty] = (gap[k:] & (offset[k:] > lo) & (offset[k:] < hi))[empty]
                out[crowded] = active[k:][crowded]
                out[partial] = breaks[partial]
            results[name + "_" + mode] = out.copy()
    eligible = both & ~empty & ~crowded & ~partial
    for label, refined in reciprocal_scale.compare(
        grid, gap, color, cut, feat, n, k, eligible, results["partner_span"], seed
    ):
        results["scale_" + label] = refined
    if axis:
        results = {key: value.swapaxes(1, 2) for key, value in results.items()}
    if native is not None:
        for resolution, images in (("grid", coarse), ("native", native)):
            variants, width = reciprocal_section.compare(
                *images, gap, axis, both & ~empty, seed, with_width=True
            )
            for label, changes in variants.items():
                maps = list(results["scale_neural"])
                for i, mask in changes.items():
                    maps[i] = mask.astype("f")
                results[resolution + "_" + label] = maps
            if resolution == "native" and width is not None:
                remaining = eligible & ~(
                    results["scale_neural"] != results["partner_span"]
                ).any((1, 2))
                remaining[list(variants["range"])] = False
                colors = reciprocal_scale.appearance(grid, gap, cut)
                frames = reciprocal_tilt.observations(*native, axis, colors, width)
                poses = reciprocal_tilt.compare(
                    *native, axis, frames, width, remaining, seed
                )
                for label, changes in poses.items():
                    maps = list(results["native_range"])
                    for i, mask in changes.items():
                        maps[i] = mask.astype("f")
                    results["tilt_" + label] = maps
                aligned = reciprocal_origin.aligned(
                    grid, masks, frames, colors, width, native[2], axis, n, k, alerts
                )
                if aligned is not None and "tilt_neural" in results:
                    normal, visible, origins, ids, missing = aligned
                    net = learn(normal, seed)
                    for name, estimate in [
                        ("copy", visible[:, ::-1]),
                        ("neural", net.predict(describe(visible > 0.5))),
                    ]:
                        placed = reciprocal_origin.translate(
                            estimate, origins, inverse=True
                        )
                        maps = list(results["tilt_neural"])
                        half = masks.shape[3]
                        for index, i in enumerate(ids):
                            patch = np.zeros(grid.shape[1:3], "f")
                            if missing[index, 0]:
                                patch[:, :half] = placed[index, 0]
                            else:
                                patch[:, -half:] = placed[index, 1, :, ::-1]
                            maps[i] = patch.T if axis else patch
                        results["origin_" + name] = maps
                gray = reciprocal_gray.compare(*native, gap, axis, colors, both, seed)
                for label, changes in gray.items():
                    maps = list(
                        results.get(
                            "origin_neural",
                            results.get("tilt_neural", results["native_range"]),
                        )
                    )
                    for i, mask in changes.items():
                        maps[i] = mask.astype("f")
                    results["gray_" + label] = maps
                baseline = results.get(
                    "gray_neural",
                    results.get(
                        "origin_neural",
                        results.get("tilt_neural", results["native_range"]),
                    ),
                )
                # Only a provisional two-body warning may be withdrawn.
                # Preserve all specific span, size, pose and color findings.
                unresolved = remaining & alerts
                for overrides in (poses, gray):
                    unresolved[list(overrides.get("neural", {}))] = False
                for label, accepted in reciprocal_verify.compatible(
                    frames, colors, width, n, k, seed
                ).items():
                    results["verify_" + label] = reciprocal_verify.review(
                        baseline, unresolved, accepted
                    )
                baseline = results.get("verify_neural", baseline)
                for label, changes in reciprocal_notch.compare(
                    *native, axis, width, baseline, seed
                ).items():
                    maps = list(baseline)
                    for i, mask in changes.items():
                        maps[i] = mask.astype("f")
                    results["notch_" + label] = maps
                surfaces = reciprocal_surface.compare(
                    *native, masks, axis, width, seed, inventory=True
                )
                for label, changes in surfaces.items():
                    if label.startswith(("inventory_", "boundary_")):
                        continue
                    maps = list(results.get("notch_covered", baseline))
                    for i, mask in changes.items():
                        maps[i] = mask.astype("f")
                    results["surface_" + label] = maps
                incoming = results.get(
                    "surface_direct_neural", results.get("notch_covered", baseline)
                )
                for label, changes in reciprocal_gap.compare(
                    *native, masks, axis, incoming, seed
                ).items():
                    maps = list(incoming)
                    for i, mask in changes.items():
                        maps[i] = mask.astype("f")
                    results["gap_" + label] = maps
                for label, changes in surfaces.items():
                    if label.startswith(("inventory_", "boundary_")):
                        maps = list(results.get("gap_normalized", incoming))
                        for i, mask in changes.items():
                            maps[i] = mask.astype("f")
                        results[label] = maps
                if "boundary_gradient" in results:
                    body_maps = results["boundary_gradient"]
                    for label, changes in reciprocal_socket.compare(
                        *native, axis, frames, width, body_maps, seed
                    ).items():
                        maps = list(body_maps)
                        for i, mask in changes.items():
                            maps[i] = mask.astype("f")
                        results["socket_" + label] = maps
    return results
