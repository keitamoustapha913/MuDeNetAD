"""Resolve a count alarm by assigning each candidate to a normal inventory role."""

import numpy as np
import torch

from context_surplus import Surplus, outline, sample
from moving_modes import crops
from moving_pair import fit_roles


def dimensions(parts):
    return np.array([p[1:3] for p in parts])


def choose(d, mode):
    # Rows are candidates, columns are visual roles.
    roles = d.argmin(1)
    closest = d.min(1)
    excess = np.bincount(roles, minlength=d.shape[1])[roles] > 1
    if mode == "repeat":
        return excess
    eligible = np.where(excess, closest, -1)
    single = np.arange(len(d)) == eligible.argmax()
    if mode == "odd":
        return single
    if mode == "mixed":
        return single if eligible.max() > 1 else excess
    raise ValueError(mode)


class RoleReview:
    @classmethod
    def learn(cls, train, valid):
        detector = Surplus.learn(train, valid)
        if detector is None or detector.count != 2 or "net" not in detector.limits:
            return None
        obj = cls()
        obj.detector = detector
        rows = [detector.space.extract(im)[1][:2] for im in train]
        pairs = [
            (im, row) for im, row in zip(train, rows, strict=True) if len(row) == 2
        ]
        shapes = np.stack([dimensions(row) for _, row in pairs])
        obj.span = float(np.quantile(shapes[:, :, 0], 0.75))
        x = np.stack([crops(im, row, obj.span) for im, row in pairs])
        obj.net = fit_roles(x, 42)
        roles = obj.labels(x.reshape(-1, 24, 64))
        obj.consistent = int((np.diff(roles.reshape(-1, 2), axis=1) != 0).sum())
        if obj.consistent <= len(pairs) / 2:
            return None
        flat = shapes.reshape(-1, 2)
        obj.centers = np.stack([np.median(flat[roles == i], 0) for i in (0, 1)])
        errors = np.abs(flat - obj.centers[roles])
        obj.spread = np.quantile(errors, 0.95, 0).clip(1)
        obj.reference = obj.encode(x.reshape(-1, 24, 64))
        obj.identities = roles
        obj.limit = float(np.quantile(obj.distance(obj.reference, roles, True), 0.95))
        return obj

    @torch.no_grad()
    def encode(self, x):
        batch = torch.from_numpy(x)[:, None]
        return (self.net[:-1](batch) + self.net[:-1](batch.flip(-2))) / 2

    def distance(self, h, roles, leave_out=False):
        dist = torch.cdist(h, self.reference)
        dist[torch.from_numpy(roles[:, None] != self.identities)] = torch.inf
        if leave_out:
            dist.fill_diagonal_(torch.inf)
        return dist.topk(5, largest=False).values.mean(1).numpy()

    def refine(self, im, prior, method="neural_mixed"):
        if prior.any():
            return prior
        return dict(self.options(im)).get(method, prior)

    @torch.no_grad()
    def labels(self, x):
        return (self.net(torch.from_numpy(x)[:, None]).flatten().numpy() > 0).astype(
            int
        )

    @torch.no_grad()
    def options(self, im):
        detector = self.detector
        space = detector.space
        parts = space.extract(im)[1]
        if len(parts) <= detector.count:
            return
        x = torch.from_numpy(sample(im, parts, space.radius))
        z = torch.stack([net(x).flatten() for net in detector.models]).mean(0).numpy()
        idx = np.argsort(-z)[: detector.count + 1]
        if z[idx[-1]] <= detector.limits["net"]:
            return
        parts = [parts[i] for i in idx]
        masks = np.array([outline(im, space, p) for p in parts])
        yield "reference", masks[-1, 0]
        errors = np.abs(dimensions(parts)[:, None] - self.centers) / self.spread
        aligned = crops(im, parts, self.span)
        roles = self.labels(aligned)
        novelty = self.distance(self.encode(aligned), roles) / max(self.limit, 1e-6)
        identity = roles[:, None] == np.arange(2)
        for source, d in [
            ("support", np.where(identity, novelty[:, None], np.inf)),
            (
                "joint",
                np.where(identity, np.maximum(novelty[:, None], errors.max(2)), np.inf),
            ),
            ("length", errors[:, :, 0]),
            ("shape", errors.max(2)),
            ("neural", np.where(roles[:, None] == np.arange(2), errors.max(2), np.inf)),
        ]:
            for mode in ("odd", "repeat", "mixed"):
                selected = choose(d, mode)
                rect, bright = masks[selected].any(0)
                tag = source + "_" + mode
                yield tag, rect
                if bright.any():
                    yield tag + "_bright", bright
