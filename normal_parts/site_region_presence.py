"""Identify material loss by learning where healthy patches belong."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .data import pose, translate
from .mode_islands import Islands
from .mode_tracks import TrackInspector, rectangle
from .repeatable import Repeatable, features, interior


def regions(box, tracks):
    if box is not None:
        return [r.mask for r in box.groups["learned"]]
    result = []
    for part in tracks.parts:
        mask = np.zeros(tracks.outer.shape, bool)
        x, y, w, h = part.box
        mask[y : y + h, x : x + w] = True
        result.append(
            cv.resize(
                mask.astype("uint8"),
                (mask.shape[1] // 4, mask.shape[0] // 4),
                interpolation=cv.INTER_NEAREST,
            )
            > 0
        )
    return result


def samples(images, masks, seed):
    rng = np.random.default_rng(seed)
    pools = [np.flatnonzero(interior(m)) for m in masks] + [
        np.flatnonzero(~np.logical_or.reduce(masks))
    ]
    rows = []
    for im in images:
        x = features(im).reshape(-1, 14)
        rows.append(np.stack([x[rng.choice(ids, 128)] for ids in pools]))
    return np.stack(rows)


def fit(data, seed):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        x = torch.from_numpy(data).transpose(0, 1).flatten(1, 2)
        mean = x.mean((0, 1))
        std = x.std((0, 1)).clamp_min(1)
        x = (x - mean) / std
        net = nn.Sequential(
            nn.Linear(x.size(-1), 48),
            nn.SiLU(),
            nn.Linear(48, 32),
            nn.SiLU(),
            nn.Linear(32, len(x)),
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.007)
        for _ in range(400):
            labels = torch.randint(len(x), (512,))
            values = x[labels, torch.randint(x.size(1), (512,))]
            loss = nn.functional.cross_entropy(net(values), labels)
            opt.zero_grad()
            loss.backward()
            opt.step()
        return net.eval(), mean, std


@torch.no_grad()
def measure(model, im, masks, offset=0):
    net, mean, std = model
    p = net((torch.from_numpy(features(im)) - mean) / std).softmax(-1).numpy()
    return np.array([p[m, i + offset].mean() for i, m in enumerate(masks)])


def align(im, tracks):
    shift = pose(im, tracks.template) if tracks else (0, 0)
    return (translate(im, shift) if tracks else im), shift


def profile(train, val, box, tracks, seed):
    masks = regions(box, tracks)
    core = [interior(m) for m in masks]
    model = fit(samples((align(im, tracks)[0] for im in train), masks, seed), seed)
    bank = np.stack([measure(model, align(im, tracks)[0], core) for im in val])
    return model, core, bank


def outline(shape, box, tracks, shift, flags):
    out = np.zeros(shape, bool)
    if box:
        for r, flag in zip(box.groups["learned"], flags, strict=True):
            if flag:
                out |= (
                    cv.resize(
                        r.mask.astype("uint8"),
                        shape[::-1],
                        interpolation=cv.INTER_NEAREST,
                    )
                    > 0
                )
    else:
        for part, flag in zip(tracks.parts, flags, strict=True):
            if flag:
                origin = np.array(part.box[:2]) - shift
                rectangle(out, origin - part.extent, origin + part.dims + part.extent)
    return out


@dataclass
class Region:
    box: object
    island: object
    tracks: object
    model: tuple
    core: list
    bank: np.ndarray

    @classmethod
    def learn(cls, train, val, seed):
        box = Repeatable.learn(train, val, seed)
        island = Islands.learn(train, val, seed) if not box else None
        tracks = (
            TrackInspector.learn(None, island, train, val, seed).model
            if island
            else None
        )
        if not box and not (tracks and tracks.parts):
            return None
        model, core, bank = profile(train, val, box, tracks, seed)
        print("regional", seed, len(core), bank.min(0), np.median(bank, 0), flush=True)
        return cls(box, island, tracks, model, core, bank)

    def options(self, im, prior):
        fallback = prior
        if self.island:
            o = self.island.options(im)
            fallback = o.get("conflict", o.get("drift", prior))
            classic = self.tracks.options(im).get("clear")
        else:
            classic = self.box.options(im)[1].get("core_1")
        image, shift = align(im, self.tracks)
        scores = measure(self.model, image, self.core)
        low = self.bank.min(0)
        middle = np.median(self.bank, 0)
        decisions = []
        for threshold in (low, 2 * low - middle, 0.5 * low):
            flag = scores < threshold
            decisions.append(
                outline(im.shape[:2], self.box, self.tracks, shift, flag)
                if flag.any()
                else fallback
            )
        control = classic if classic is not None and classic.any() else fallback
        return [
            fallback,
            control,
            *decisions,
            control if classic is not None and classic.any() else decisions[1],
        ]
