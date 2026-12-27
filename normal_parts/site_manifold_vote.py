"""Combine independent reconstructions on one healthy-selected landmark model."""

from dataclasses import dataclass

import numpy as np

from .site_manifold import (
    Crowd,
    Reconstruction,
    choose,
    locate,
    observations,
    peak,
    project,
)

PRIMARY = (42, 7, 13, 31)
REPEAT = (17, 23, 37, 53)


def vote(predictions, minimum):
    if not 1 <= minimum <= len(predictions):
        raise ValueError("Invalid vote requirement")
    return np.sum(predictions, axis=0) >= minimum


@dataclass
class Consensus:
    model: Crowd
    floor: float
    members: list

    @classmethod
    def fit(cls, model, train, val, seeds=PRIMARY):
        t, v = [locate(model.detector, ims) for ims in (train, val)]
        examples = observations(train, t, model.radius)
        healthy = observations(val, v, model.radius)
        members = []
        for seed in seeds:
            net = Reconstruction.learn(examples, seed)
            fields = net.maps(healthy)["reconstruct"]
            limits = {r: float(max(peak(f, r)[0] for f in fields)) for r in (8, 10)}
            members.append((net, limits))
        return cls(model, float(v[:, :-1, 2].min()), members)

    @classmethod
    def learn(cls, train, val):
        models = {s: Crowd.learn(train, val, s) for s in (42, 7)}
        best, _ = choose(models, val)
        return None if best is None else cls.fit(models[best], train, val)

    def options(self, image):
        points = locate(self.model.detector, [image])
        features = observations([image], points, self.model.radius)
        fields = [net.maps(features)["reconstruct"] for net, _ in self.members]
        out = {}
        for r in (8, 10):
            votes = []
            for maps, (_, limits) in zip(fields, self.members, strict=True):
                mask = np.zeros(image.shape[:2], bool)
                for field, p in zip(maps, points[0, :-1], strict=True):
                    if p[2] < self.floor:
                        continue
                    anchor = peak(field, r)
                    if anchor[0] > limits[r]:
                        mask |= project(
                            field, p, self.model.radius, mask.shape, anchor, 0.25
                        )
                votes.append(mask)
            if any(m.any() for m in votes):
                for n in (1, 2, 3):
                    combined = vote(votes, n)
                    if combined.any():
                        out[f"{r}_{n}"] = combined
        return out

    def refine(self, image, prior):
        return prior if prior.any() else self.options(image).get("8_2", prior)
