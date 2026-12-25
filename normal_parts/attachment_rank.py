"""Estimate local attachment pose from pairs with consistent normal measurements."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from .axis_balance import outline
from .paired_direction import candidates, direction, fit, sample
from .paired_extent import adjust, lengths


def examples(axis, train, rows):
    reverse = []
    pairs = []
    endpoints = []
    data = []
    labels = []
    for im, row in zip(train, rows, strict=True):
        views, grid, _ = axis.pose.observe(im, row)
        observed = lengths(axis.endpoint, views[None])[0]
        if (abs(np.sort(observed) - axis.expected) > axis.tolerance).any():
            continue
        pairs.extend(views)
        endpoints.extend(observed)
        delta = grid[:, 0, -1] - grid[:, 0, 0]
        labels.append(np.rad2deg(np.arctan2(delta[:, 1], delta[:, 0])) % 360)
        reverse.append(
            sample(
                im, row[:2], axis.pose.radius, labels[-1][:, None] + 180, compact=False
            )[0][:, 0]
        )
        data.append(candidates(im, row[:2], axis.pose.radius))
    return data, labels, np.asarray(pairs), np.asarray(endpoints), np.asarray(reverse)


@dataclass
class AttachmentRank:
    axis: object
    net: torch.nn.Module
    tips: nn.Module
    contrast: nn.Module
    floor: float
    pairs: int

    @classmethod
    def learn(cls, axis, train, val, rows, seed):
        data, labels, views, ends, reverse = examples(axis, train, rows["train"])
        if len(data) < 8:
            return None
        net = fit(data, labels, seed)
        rejected = lengths(axis.endpoint, reverse).flatten()
        hard = crops(reverse.reshape(-1, *views.shape[1:]), rejected)
        obj = cls(
            axis,
            net,
            fit_tips(views, ends, seed),
            fit_tips(views, ends, seed, hard=hard),
            0,
            len(data),
        )
        obj.floor = min(
            float(obj.scores(im, row).amax(1).min())
            for im, row in zip(val, rows["val"], strict=True)
        )
        return obj

    @torch.no_grad()
    def scores(self, im, row):
        x = (
            torch.from_numpy(candidates(im, row[:2], self.axis.pose.radius))
            .reshape(-1, 1, 17, 30)
            .float()
            / 128
            - 1
        )
        return self.net(x).reshape(2, 120)


def crops(views, ends):
    """Align the same local window around each proposed endpoint."""
    columns = (ends[:, None] + np.arange(-16, 8)).clip(0, views.shape[-1] - 1)
    return (
        torch.from_numpy(np.take_along_axis(views, columns[:, None], axis=2)).float()
        / 128
        - 1
    )


def fit_tips(views, ends, seed, steps=400, *, hard=None):
    torch.manual_seed(seed)
    net = nn.Sequential(
        nn.Conv2d(1, 8, 5, 2, padding=2),
        nn.SiLU(),
        nn.Conv2d(8, 16, 3, 2, padding=1),
        nn.SiLU(),
        nn.Conv2d(16, 16, 3, 2, padding=1),
        nn.SiLU(),
        nn.Flatten(),
        nn.Linear(16 * 7 * 3, 1),
    )
    rng = np.random.default_rng(seed)
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    for step in range(steps):
        ids = rng.integers(len(ends), size=32)
        positive = ends[ids] + rng.integers(-2, 3, len(ids))
        other = rng.integers(1, views.shape[-1], len(ids))
        other = np.where(abs(other - ends[ids]) <= 6, other // 2, other)
        x = torch.cat([crops(views[ids], v) for v in (positive, other)])
        if hard is not None:
            x[-16:] = hard[ids[-16:]]
        if step % 2:
            x = x.flip(1)
        x = x.roll(int(rng.integers(-4, 5)), 1) + torch.randn(len(x), 1, 1) * 0.07
        logits = net(x[:, None]).flatten()
        loss = nn.functional.binary_cross_entropy_with_logits(
            logits, (torch.arange(len(x)) < len(ids)).float()
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


@torch.no_grad()
def proposals(model, im, row):
    scores = model.scores(im, row)
    angles = direction(scores).numpy()
    axis = model.axis
    views, grid = sample(im, row[:2], axis.pose.radius, angles[:, None], compact=False)
    views, grid = views[:, 0], grid[:, 0]
    obs = lengths(axis.endpoint, views[None])[0]
    windows = crops(views, obs)[:, None]
    conf = model.tips(windows).flatten().numpy()
    check = model.contrast(windows).flatten().numpy()
    repairs = axis.learned["joint"].intervals(obs)
    coords = adjust(views, grid, obs)

    def draw(intervals):
        return outline(im.shape[:2], coords, axis.bounds, intervals)

    short = [t for t in repairs if obs[t[0]] < axis.expected.min() - axis.tolerance]
    return (
        scores.amax(1).tolist(),
        conf.tolist(),
        check.tolist(),
        obs.tolist(),
        {
            "raw": draw(repairs),
            "contrast": draw([t for t in short if check[t[0]] > 0]),
            "pair": draw(short if check.min() > 0 else []),
            "unrestricted": draw([t for t in repairs if check[t[0]] > 0]),
            "confident": draw(repairs if scores.amax(1).min() >= model.floor else []),
            "short": draw(short),
            "half": draw([t for t in short if obs[t[0]] >= axis.expected.min() * 0.5]),
            "tip": draw([t for t in short if conf[t[0]] > 0]),
            "both": draw(short if conf.min() > 0 else []),
            "verified": draw([t for t in repairs if conf[t[0]] > 0]),
        },
    )


def accept(previous, candidate, observed, row, spare_limit, *, rule="supported"):
    """Keep earlier masks unless a different, independently supported repair exists."""
    if not candidate.any():
        return False
    if not previous.any():
        return True
    if rule == "fallback" or (previous & candidate).any():
        return False
    if rule == "separate":
        return True
    if rule != "supported":
        raise ValueError(f"Unknown agreement rule: {rule}")
    # Replacing a prior alarm needs two unambiguous landmarks and enough
    # visible material to fill the tip classifier's entire upstream window.
    return min(observed) >= 16 and min(row[:2, 2]) > spare_limit


@dataclass
class AttachmentContext:
    prior: object
    detector: object
    rank: AttachmentRank | None
    spare_limit: float

    @classmethod
    def learn(cls, train, val, seed=42):
        from .axis_consensus import ConsensusContext
        from .embedding_extent import NeighborhoodContext

        prior = NeighborhoodContext.learn(train, val, seed)
        scene = prior
        while not isinstance(scene, ConsensusContext):
            scene = scene.prior
        if scene.consensus is None:
            return cls(prior, None, None, 0.0)
        rows = {
            g: np.stack([np.column_stack(scene.detector.locate(im)) for im in batch])
            for g, batch in (("train", train), ("val", val))
        }
        rank = AttachmentRank.learn(scene.consensus.axis, train, val, rows, seed)
        return cls(prior, scene.detector, rank, float(rows["val"][:, 2, 2].max()))

    def predict(self, image):
        previous = self.prior.predict(image)
        if self.rank is None:
            return previous
        row = np.column_stack(self.detector.locate(image))
        _, _, _, observed, masks = proposals(self.rank, image, row)
        candidate = masks["contrast"]
        return (
            candidate
            if accept(previous, candidate, observed, row, self.spare_limit)
            else previous
        )
