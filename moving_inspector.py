"""Fit normal mobile inventory models and return a mask for one new frame."""

import numpy as np
import torch

import moving_remainder as residual
from moving_balance import confidence
from moving_evidence import candidates, fit, strengths, tensor
from moving_excess import Attribution, selected
from moving_exchange import describe
from normal_parts.motif_space import MotifSpace
from normal_parts.patch_search import PatchSearch


def collect(images, search):
    points, tiles = zip(*(candidates(im, search) for im in images), strict=True)
    return np.stack(points), tensor(tiles)


def prepare(train, valid):
    search = PatchSearch.learn(train)
    if search is None:
        return None
    space = MotifSpace(search, train)
    samples = [space.extract(im) for im in train]
    areas = residual.ranks(samples)
    count = residual.discover(areas)
    if not count:
        return None
    grids = residual.fields(train)
    target = residual.labels(space, samples, grids.shape[1:], count)
    area_scale = np.median(areas[:, count - 1])
    validation = (
        residual.ranks([space.extract(im) for im in valid])[:, count - 1] / area_scale
    )
    _, bank = collect(train, search)
    points, held = collect(valid, search)
    return (
        space,
        bank,
        points,
        held,
        count,
        area_scale,
        grids,
        target,
        residual.fields(valid),
        validation,
    )


class MovingInspector:
    def __init__(self, data, seed):
        space, bank, points, held, count, scale, grids, target, valid, areas = data
        self.space = space
        self.shape = space.area.shape
        self.count = count
        self.scale = scale
        search = space.search
        k = search.count
        width = 4 * round(search.outer * max(self.shape) / 192) + 1
        self.group = Attribution(bank, k, width, seed)
        with torch.no_grad():
            model = self.group.model
            self.limit = model(describe(held[:, :k])).max()
            self.floor = confidence(model, describe(bank[:, :k])).quantile(0.1)
        self.intact = fit(bank, k, seed, False)
        self.partial = fit(bank, k, seed, True)
        self.extra = max(0.5, np.sort(strengths(self.intact, held))[:, -k - 1].max())
        self.weak = np.sort(strengths(self.partial, held))[:, -k].min()
        self.rank = points[:, k - 1, 2].min()
        self.net = residual.pixel_model(grids, target, search.outer, seed)
        self.cutoff = np.percentile(grids, 90)
        mass = residual.mass(self.net, valid, search.outer, self.cutoff)
        self.typical = np.median(mass)
        if self.typical <= 0:
            raise ValueError("No validation evidence")
        self.minimum = (areas + mass / self.typical).min()

    @torch.no_grad()
    def predict(self, image):
        if image.shape[:2] != self.shape:
            raise ValueError("Unexpected frame size")
        search = self.space.search
        k = search.count
        points, crops = candidates(image, search)
        tiles = tensor(crops[None])
        ids = selected(strengths(self.intact, tiles)[0], k, self.extra)
        if ids is not None:
            return self.group.outlines(self.shape, points, tiles[0], ids)["specific"]
        short = (
            points[k - 1, 2] < self.rank
            and np.sort(strengths(self.partial, tiles)[0])[-k] < self.weak
        )
        x = describe(tiles[:, :k])
        model = self.group.model
        mismatch = (
            model(x).item() > self.limit.item()
            and confidence(model, x).item() >= self.floor.item()
        )
        sample = self.space.extract(image)
        if short or mismatch:
            return sample[0]
        area = residual.ranks([sample])[0, self.count - 1] / self.scale
        mass = residual.mass(
            self.net, residual.fields([image]), search.outer, self.cutoff
        )[0]
        if area + mass / self.typical < self.minimum:
            return sample[0]
        return np.zeros(self.shape, bool)
