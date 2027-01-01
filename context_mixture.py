"""Estimate which inventory changes persist when the crop context varies."""

import torch
from torch.nn import functional as F

from moving_balance import confidence, fit
from moving_evidence import candidates, tensor
from moving_exchange import describe
from normal_parts.patch_search import PatchSearch


def centered(tiles, margin):
    if margin == 0:
        return tiles
    n, k = tiles.shape[:2]
    inner = tiles.flatten(0, 1)[:, :, margin:-margin, margin:-margin]
    return F.interpolate(
        inner, size=(24, 24), mode="bilinear", align_corners=False
    ).reshape(n, k, 3, 24, 24)


def encode(images, search):
    return tensor([candidates(im, search)[1][: search.count] for im in images])


@torch.no_grad()
def readings(model, x):
    probs = model.assignments(x)
    bins = probs.argmax(-1)
    frequencies = F.one_hot(bins, probs.shape[-1]).sum(1)
    exact = (frequencies == model.expected.round()).all(1)
    return torch.stack([model(x), confidence(model, x), exact.float()], 1).tolist()


def learn(tiles, held, margin, seed):
    bank = describe(centered(tiles, margin))
    valid = describe(centered(held, margin))
    model = fit(bank, seed)
    clean = readings(model, bank)
    check = readings(model, valid)
    limit = max(r[0] for r in check)
    floor = float(torch.tensor([r[1] for r in clean]).quantile(0.1))
    info = [
        model.expected.tolist(),
        int(sum(r[2] for r in clean)),
        int(sum(r[2] for r in check)),
        limit,
        floor,
    ]
    return model, info


class Mixture:
    @classmethod
    def learn(cls, train, valid, margins, search=None, seeds=(42, 7)):
        obj = cls()
        obj.search = PatchSearch.learn(train) if search is None else search
        if obj.search is None:
            return None
        a, b = [encode(images, obj.search) for images in (train, valid)]
        obj.members = {
            (margin, seed): learn(a, b, margin, seed)
            for margin in margins
            for seed in seeds
        }
        return obj

    @torch.no_grad()
    def inconsistent(self, im):
        tiles = encode([im], self.search)
        for (margin, _), (net, info) in self.members.items():
            value = net(describe(centered(tiles, margin))).item()
            if value <= info[3]:
                return False
        return bool(self.members)


class InventoryCheck:
    @classmethod
    def learn(cls, train, valid, seeds=(42, 7)):
        from context_census_review import Shortage

        obj = cls()
        obj.shortage = Shortage.learn(train, valid, seeds=seeds)
        if obj.shortage is None:
            return None
        obj.space = obj.shortage.review.detector.space
        obj.mix = Mixture.learn(
            train, valid, (0, 2, 4, 6), search=obj.space.search, seeds=seeds
        )
        return obj

    def missing(self, im):
        from context_census import estimates
        from context_census_review import deficient, inspect, route

        if not any(
            deficient(estimates(m.model, im), m.healthy, m.target, "single")
            for m in self.shortage.models
        ):
            return False
        review = self.shortage.review
        values, _ = inspect(review, im)
        return route(values, review.detector.limits["net"]) == "space"

    def propose(self, im):
        mix = self.mix.inconsistent(im)
        shortage = self.missing(im)
        if mix or shortage:
            return mix, shortage, self.space.extract(im)[0]
        return None

    def refine(self, im, prior):
        if prior.any():
            return prior
        choice = self.propose(im)
        return prior if choice is None else choice[2]
