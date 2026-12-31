"""Align recurring panels by appearance and inspect their surfaces."""

import argparse
import json
import logging
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from . import panel_motion, site_panel
from . import part_displacement as pd
from .discovery import appearance_modes, histogram
from .site_aligned_support import warp


def locate(im, center, ref):
    h, w = ref.shape
    pad = min(h, w) // 3
    x, y = np.rint(center).astype(int) - np.array([w // 2, h // 2])
    u, v = max(0, x - pad), max(0, y - pad)
    gray = cv.cvtColor(im, cv.COLOR_BGR2GRAY).astype("f")
    search = gray[v : y + h + pad, u : x + w + pad]
    if search.shape[0] < h or search.shape[1] < w:
        return None
    dx, dy = cv.minMaxLoc(cv.matchTemplate(search, ref, cv.TM_CCOEFF_NORMED))[3]
    frame = np.float32([[1, 0, u + dx], [0, 1, v + dy]])
    tile = warp(gray, frame, ref.shape)
    try:
        _, a = cv.findTransformECC(
            ref,
            tile,
            np.eye(2, 3, dtype="f"),
            cv.MOTION_EUCLIDEAN,
            (3, 30, 0.0001),
            None,
            3,
        )
        if np.isfinite(a).all() and abs(a[0, 1]) < 0.3 and abs(a[:, 2]).max() < pad:
            frame = frame @ np.vstack([a, [0, 0, 1]])
    except cv.error:
        pass
    return warp(im, frame, ref.shape), frame


def template(images, center, shape, observed):
    tiles = [
        cv.getRectSubPix(
            cv.cvtColor(images[i], cv.COLOR_BGR2GRAY), shape, tuple(c.astype("f"))
        )
        for i, c in observed
    ]
    if len(tiles) < 10:
        return None
    ref = np.mean(tiles, 0, dtype="f")
    for _ in range(2):
        aligned = [
            item[0]
            for i, c in observed
            if (item := locate(images[i], center, ref)) is not None
        ]
        if not aligned:
            return None
        ref = np.mean(
            [cv.cvtColor(tile, cv.COLOR_BGR2GRAY) for tile in aligned], 0, dtype="f"
        )
    return ref


WINDOW = 7


class Layout:
    @classmethod
    def learn(cls, train, valid, seed=42, measure=panel_motion.explain):
        rows = [site_panel.candidates(im) for im in train]
        if sum(bool(r) for r in rows) < 0.6 * len(train):
            return None
        groups = site_panel.discover_groups(rows, np.zeros((len(train), 2)))
        if not groups:
            return None
        labels = appearance_modes(train)
        self = cls()
        self.centroids = np.stack(
            [
                np.mean([histogram(im) for im in train[labels == k]], 0)
                for k in np.unique(labels)
            ]
        )
        modes = np.array([self.mode(im) for im in valid])
        self.refs = {}
        for i, (rects, ids) in enumerate(groups):
            box = np.median(rects, 0)
            shape = tuple(map(int, np.rint(box[2:] + min(box[2:]) / 4)))
            if min(shape) < 48 or max(shape) > min(train.shape[1:3]):
                continue
            for k in np.unique(labels):
                observed = [
                    (idx, r[:2])
                    for idx, r in zip(ids, rects, strict=True)
                    if labels[idx] == k
                ]
                held = valid[modes == k]
                if len(held) < 2:
                    continue
                ref = template(train, box[:2], shape, observed)
                if ref is None:
                    continue
                errors = measure(train[labels == k], held, box[:2], ref, seed)
                logging.getLogger(__name__).info(
                    "panel %s mode %s fixed, aligned, shuffled MSE %s", i, k, errors
                )
                if panel_motion.predictable(*errors):
                    self.refs[(i, int(k))] = (box[:2], ref)
        return self if self.refs else None

    def mode(self, im):
        return int(np.linalg.norm(self.centroids - histogram(im), axis=1).argmin())

    def aligned(self, im):
        mode = self.mode(im)
        return [
            (key, *item)
            for key, (c, r) in self.refs.items()
            if key[1] == mode and (item := locate(im, c, r)) is not None
        ]


def texture(tile):
    gray = cv.cvtColor(tile, cv.COLOR_BGR2GRAY).astype("f")
    return cv.blur(np.abs(gray - cv.GaussianBlur(gray, (0, 0), 2)), (WINDOW, WINDOW))


def envelope(train, normal):
    # Allow for local registration uncertainty over the texture window.
    kernel = np.ones((WINDOW, WINDOW), "B")
    mu = cv.dilate(train.mean(0), kernel)
    sd = cv.dilate(train.std(0).clip(1), kernel)
    peak = cv.dilate(normal.max(0), kernel)
    return mu, sd, float(((peak - mu) / sd).max())


@torch.no_grad()
def strongest(net, group, tile, stats):
    _, mean, std = group
    x = torch.from_numpy(pd.reduce(tile))
    scores = net(pd.features(x[None], mean[None], std[None]))[0, 0].numpy()
    mask = cv.resize(
        (scores > 0).astype("B"), tile.shape[1::-1], interpolation=cv.INTER_NEAREST
    )
    n, cc = cv.connectedComponents(mask)
    if n < 2:
        return None
    mu, sd, _ = stats
    field = (texture(tile) - mu) / sd
    point = np.unravel_index(np.where(mask, field, -np.inf).argmax(), mask.shape)
    return float(field[point]), np.uint8(cc == cc[point])


class Inspector:
    @classmethod
    def learn(cls, root, motion_seed=42):
        train = pd.load_normals(root / "train/good")
        valid = pd.load_normals(root / "validation/good")
        return cls.fit(train, valid, motion_seed)

    @classmethod
    def fit(cls, train, valid, motion_seed=42, *, seeds=pd.SEEDS):
        layout = Layout.learn(train, valid, motion_seed)
        if layout is None:
            return {}
        rows = [layout.aligned(im) for images in (train, valid) for im in images]
        groups = pd.statistics(rows[: len(train)])
        if not groups:
            return {}
        stats = {}
        for key, (bank, _, _) in groups.items():
            samples = np.stack(
                [texture(t) for row in rows for k, t, _ in row if k == key]
            )
            stats[key] = envelope(samples[: len(bank)], samples)
        limit = max(v[2] for v in stats.values())
        models = {}
        for seed in seeds:
            model = cls()
            model.layout, model.stats, model.groups, model.limit = (
                layout,
                stats,
                groups,
                limit,
            )
            model.net = pd.fit(groups, seed)
            models[seed] = model
        return models

    def predict(self, image, prior):
        if prior.any():
            return prior
        out = np.zeros(image.shape[:2], "B")
        for k, t, m in self.layout.aligned(image):
            if k not in self.groups:
                continue
            candidate = strongest(self.net, self.groups[k], t, self.stats[k])
            if candidate is not None and candidate[0] > self.limit:
                out |= cv.warpAffine(
                    candidate[1], m, out.shape[::-1], flags=cv.INTER_NEAREST
                )
        return out > 0


def record(root, motion_seed=42):
    models = Inspector.learn(root, motion_seed)
    if not models:
        return None
    data = {str(s): [{"texture": m.limit}, {}] for s, m in models.items()}
    for group in pd.GROUPS:
        for path in sorted((root / "test" / group).glob("*.png")):
            image = pd.read(path)
            empty = np.zeros(image.shape[:2], bool)
            for s, m in models.items():
                mask = m.predict(image, empty)
                if mask.any():
                    truth = (
                        empty
                        if group == "good"
                        else pd.load_mask(root, group, path, empty.shape)
                    )
                    data[str(s)][1][group + "/" + path.stem] = pd.count(mask, truth)
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    parser.add_argument("--motion-seed", type=int, default=42)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(
        json.dumps(
            {r.name: record(r, args.motion_seed) for r in args.roots}, allow_nan=False
        )
    )
