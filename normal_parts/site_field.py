"""Learn how far a change extends from the ends of a variable appearance region."""

import cv2 as cv
import numpy as np
import torch

from .data import pose, translate


def profile(im, ref, scale, core):
    delta = im.astype("f") - ref
    n = core.sum(1).clip(1)[:, None]

    def average(x):
        return (x * core[..., None]).sum(1) / n

    local = delta / (scale + 5)
    return np.concatenate(
        [
            average(delta) / 30,
            average(abs(delta)) / 30,
            average(local),
            average(abs(local)),
        ],
        1,
    ).astype("f")


def fit(x, seed):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        z = torch.from_numpy(x)
        net = torch.nn.Sequential(
            torch.nn.Linear(12, 24), torch.nn.SiLU(), torch.nn.Linear(24, 1)
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.01)
        for _ in range(300):
            v = z[torch.randint(len(z), (512,)), torch.randint(z.size(1), (512,))]
            target = torch.randint(2, (512, 1)).float()
            a = torch.randn(512, 3) * target
            d = a * (0.5 + torch.rand(512, 1) * 2)
            v = v + torch.cat([a, a.abs(), d, d.abs()], 1)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(net(v), target)
            opt.zero_grad()
            loss.backward()
            opt.step()
        return net.eval()


def predict(net, x):
    with torch.no_grad():
        return net(torch.from_numpy(x)).sigmoid().numpy()[..., 0]


def extend(core, outer):
    band = core.copy()
    ends = np.flatnonzero(core.sum(1) > 5)
    if len(ends) < 20:
        return None
    a, b = ends[[0, -1]]
    band[:a] = outer[a]
    band[b + 1 :] = outer[b]
    return band, (a, b)


def scores(model, x):
    return [
        cv.blur(v.astype("f")[:, None], (1, 9))[:, 0]
        for v in (predict(model, x), x[:, 9:].mean(1) > 2)
    ]


def lengths(score, ends):
    a, b = ends
    result = []
    for start, step in ((a, 1), (a - 10, -1), (b, -1), (b + 10, 1)):
        indices = np.arange(len(score))[start::step] if 0 <= start < len(score) else []
        result.append(
            next((i for i, j in enumerate(indices) if score[j] < 0.6), len(indices))
        )
    return np.array(result)


def proposal(score, ends, limit, outer, band):
    a, b = ends
    size = lengths(score, ends)
    active = np.where(size > limit, size, 0)
    if not active.any():
        return None
    mask = np.zeros_like(outer)
    inside = outer.copy()
    for lo, hi in ((a - 5, a + active[0]), (b + 1 - active[2], b + 6)):
        if hi - lo > 5:
            mask[max(0, lo) : hi] = outer[max(0, lo) : hi]
            inside[max(0, lo) : hi] = False
    # A widespread mismatch elsewhere calls for the original relationship warning.
    remaining = inside & band
    if (
        remaining.sum() < 0.25 * (outer & band).sum()
        or (score[:, None] * remaining).sum() > 0.5 * remaining.sum()
    ):
        return None
    if active[1]:
        mask[max(0, a - 9 - active[1]) : a - 5] = band[
            max(0, a - 9 - active[1]) : a - 5
        ]
    if active[3]:
        mask[b + 6 : b + 10 + active[3]] = band[b + 6 : b + 10 + active[3]]
    return mask if mask.any() else None


class Field:
    names = ("field_raw", "field", "field_guard", "field_tracks")

    @classmethod
    def learn(cls, region, train, val, seed):
        if region is None or region.island is None:
            return None
        self = cls()
        self.island = obj = region.island
        self.tracks = region.tracks
        y, x = np.nonzero(obj.outer)
        self.horizontal = np.ptp(x) > np.ptp(y)
        core = self.orient(obj.core)
        self.outer = self.orient(obj.outer)
        extension = extend(core, self.outer)
        if extension is None:
            return None
        self.band, self.ends = extension
        aligned = np.stack([self.align(im) for im in train])
        labels = np.linalg.norm(obj.colors[:, None] - obj.centers, axis=-1).argmin(1)
        if len(np.unique(labels)) != len(obj.centers):
            return None
        self.ref = np.stack(
            [aligned[labels == i].mean(0, dtype="f") for i in range(len(obj.centers))]
        )
        self.scale = np.stack(
            [aligned[labels == i].std(0, dtype="f") for i in range(len(obj.centers))]
        )
        samples = np.stack(
            [
                profile(im, self.ref[i], self.scale[i], core)
                for im, i in zip(aligned, labels, strict=True)
            ]
        )
        self.net = fit(samples[:, core.any(1)], seed)
        self.limit = np.maximum(
            9,
            np.max(
                [[lengths(s, self.ends) for s in self.evaluate(im)[0]] for im in val], 0
            ),
        )
        return self

    def orient(self, x):
        return x.swapaxes(0, 1) if self.horizontal else x

    def align(self, im):
        return self.orient(translate(im, pose(im, self.island.template)))

    def evaluate(self, im):
        (_, i, *_), shift = self.island.measure(im)
        z = self.orient(translate(im, shift))
        return scores(
            self.net, profile(z, self.ref[i], self.scale[i], self.band)
        ), tuple(-v for v in shift)

    def options(self, im, prior):
        values, shift = self.evaluate(im)
        out = []
        for score, limit in zip(values, self.limit, strict=True):
            m = proposal(score, self.ends, limit, self.outer, self.band)
            out.append(
                translate(self.orient(m).astype("uint8"), shift) > 0
                if m is not None
                else prior
            )
        neural, raw = out
        overlap = (prior & neural).any() or not prior.any()
        guarded = neural if overlap else prior
        tracked = guarded
        # A displaced part can also change the surrounding color profile.
        if (
            guarded is not prior
            and prior.any()
            and self.tracks is not None
            and np.array_equal(self.tracks.options(im).get("clear"), prior)
        ):
            tracked = prior
        return [raw, neural, guarded, tracked]
