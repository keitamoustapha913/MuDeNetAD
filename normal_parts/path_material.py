"""Learn a material mask between recurring supports from healthy examples."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch
from torch import nn

from . import span_profile as sp
from .bridge import discover, ends, measure
from .item_film import GROUPS, count, load_mask, load_normals, read
from .path_shift import PathShift, fit, strongest, supported, windows


def crop(im, cut):
    boxes = ends(im, cut)
    if len(boxes) != 2:
        return None
    left = boxes[0][0] + boxes[0][2]
    right = boxes[1][0]
    if left >= right:
        return None
    return left, im[:, left:right], boxes


@torch.random.fork_rng(devices=[])
def palette(pairs, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    samples = []
    for im, mask in pairs:
        for label in (False, True):
            ids = rng.choice(np.flatnonzero(mask == label), 256)
            samples.append(im.reshape(-1, 3)[ids])
    x = torch.tensor(np.stack(samples).reshape(-1, 3)).float() / 128 - 1
    y = torch.arange(len(x)) // 256 % 2
    net = nn.Sequential(
        nn.Linear(3, 24), nn.SiLU(), nn.Linear(24, 16), nn.SiLU(), nn.Linear(16, 1)
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.01)
    for _ in range(500):
        idx = torch.randint(len(x), (512,))
        loss = nn.functional.binary_cross_entropy_with_logits(
            net(x[idx]).flatten(), y[idx].float()
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        grid = torch.cartesian_prod(*([torch.arange(4, 256, 8)] * 3))
        return (net(grid.float() / 128 - 1) > 0).numpy().reshape(32, 32, 32)


def segment(table, strip):
    selected = table[tuple((strip >> 3).transpose(2, 0, 1))]
    return (
        cv.morphologyEx(selected.astype("B"), cv.MORPH_OPEN, np.ones((3, 3), "B")) > 0
    )


def valid_mass(model, bank):
    score, span = strongest(model.score(bank)[0])
    return score if supported(bank, span) else 0.0


def extend(view, mask, eligible):
    extra = sp.binary_propagation(view.any(0) & eligible, mask=eligible)
    view |= mask & extra & ~view.any(0)


def include_overlap(view, mask, width, upper):
    # The predicted step can sit just beyond the end of the doubled section.
    # Require a nearby peak above the normal range before following its shoulders.
    thickness = mask.sum(0)
    near = (
        cv.dilate(
            view.any(0).astype("B")[None], np.ones((1, 2 * round(width / 2) + 1), "B")
        )[0]
        > 0
    )
    region = sp.binary_propagation(near & (thickness > upper), mask=thickness >= upper)
    view |= mask & region & ~view.any(0)


class MaterialPath:
    @classmethod
    def learn(cls, train, val, seed):
        layout = discover(train, seed)
        if layout is None:
            return None
        self = cls()
        self.cut, self.axis = layout
        pairs = []
        for image in train:
            im = self.orient(image)
            item = crop(im, self.cut)
            if item is not None:
                _, strip, boxes = item
                mask, points, _ = measure(im, boxes, self.cut)
                if points is not None and not mask.all():
                    pairs.append((strip, mask))
        if len(pairs) < 0.9 * len(train):
            return None
        self.table = palette(pairs, seed)
        masks = [segment(self.table, strip) for strip, _ in pairs]
        self.width = float(np.median([np.median(m.sum(0)) for m in masks]))
        self.upper = float(np.quantile(np.concatenate([m.sum(0) for m in masks]), 0.99))
        size = 4 * round(self.width) + 1
        if self.width < 4 or min(m.shape[1] for m in masks) < size:
            return None
        bank = [windows(m, self.width) for m in masks]
        self.shift = PathShift((), 0, self.width, fit(torch.cat(bank), seed), 0)
        rows = [
            np.lib.stride_tricks.sliding_window_view(
                sp.profile(m, self.width), size, axis=1
            ).transpose(1, 0, 2)[:: size // 2]
            for m in masks
        ]
        self.profile = sp.Profile(
            None, sp.fit(torch.tensor(np.concatenate(rows)), seed), np.zeros(2)
        )
        for images in (train, val):
            for image in images:
                sample = self.sample(image)
                if sample is not None:
                    score = valid_mass(self.shift, windows(sample[1], self.width))
                    self.shift.limit = max(score, self.shift.limit)
        return self

    def orient(self, image):
        return image.swapaxes(0, 1) if self.axis else image

    def sample(self, image):
        item = crop(self.orient(image), self.cut)
        if item is None or item[1].shape[1] <= 2 * round(self.width):
            return None
        return item[0], segment(self.table, item[1])

    def propose(self, image):
        sample = self.sample(image)
        if sample is None:
            return None
        left, mask = sample
        pred = self.shift.project(mask, left, self.orient(image).shape[:2]).get(
            "learned"
        )
        if pred is None or not pred.any():
            return None
        view = pred[:, left : left + mask.shape[1]]
        t = sp.profile(mask, self.width)
        eligible = (self.profile.score(t)[1] > 0) & (t[0] >= 0.5)
        extend(view, mask, eligible)
        include_overlap(view, mask, self.width, self.upper)
        return self.orient(pred)

    def predict(self, image, prior):
        if prior.any():
            return prior
        out = self.propose(image)
        return prior if out is None else out


def record(root):
    train, val = [load_normals(root / g / "good") for g in ("train", "validation")]
    result = {}
    for seed in (42, 7):
        model = MaterialPath.learn(train, val, seed)
        if model is None:
            result[str(seed)] = None
            continue
        rows = {}
        for g in GROUPS:
            for path in sorted((root / "test" / g).glob("*.png")):
                image = read(path)
                mask = model.propose(image)
                if mask is not None:
                    truth = (
                        np.zeros_like(mask)
                        if g == "good"
                        else load_mask(root, g, path, mask.shape)
                    )
                    rows[g + "/" + path.stem] = count(mask, truth)
        result[str(seed)] = [model.width, model.shift.limit, model.upper, rows]
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(
        json.dumps(
            {r.name: record(r) for r in parser.parse_args().roots}, allow_nan=False
        )
    )
