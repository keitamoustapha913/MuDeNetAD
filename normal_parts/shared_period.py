"""Estimate unexpected periodic texture using normal examples and simulated changes."""

import numpy as np
import torch
from torch import nn

from . import mobile_faint as faint
from . import mobile_pitch as pitch
from . import mobile_ridge as ridge
from .mobile_counts import gray_image
from .motif_space import gray


@torch.random.fork_rng(devices=[])
def contrast(bank, seed):
    torch.manual_seed(seed)
    x = torch.tensor(bank, dtype=torch.float32)
    center = x.mean(0)
    scale = x.std(0).clamp_min(0.1)
    x = (x - center) / scale
    net = nn.Sequential(
        nn.Linear(x.shape[1], 32),
        nn.SiLU(),
        nn.Linear(32, 16),
        nn.SiLU(),
        nn.Linear(16, 1),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    for _ in range(600):
        sample = x[torch.randint(len(x), (256,))]
        corrupted = sample.clone()
        idx = torch.randint(x.shape[1], (256,))
        corrupted[torch.arange(256), idx] += torch.randn(256) * 4
        scores = net(torch.cat([sample, corrupted]))[:, 0]
        loss = nn.functional.binary_cross_entropy_with_logits(
            scores, (torch.arange(512) >= 256).float()
        )
        opt.zero_grad()
        loss.backward()
        opt.step()

    @torch.no_grad()
    def score(f):
        return (
            net((torch.tensor(f, dtype=torch.float32) - center) / scale).numpy().ravel()
        )

    return score


class Period:
    @classmethod
    def learn(cls, train, valid, seed, *, control=True):
        a = np.stack([gray_image(im) for im in train])
        spec = pitch.discover(a[:64])
        if spec is None or spec[0] < 0.6:
            return None
        found = pitch.elongated(a, spec)
        if found is None:
            return None
        level, _, pairs = found
        obj = cls()
        obj.ratio = pitch.proportions(pitch.templates(a, pairs), level)
        raw = [gray(im) for im in train]
        held = [gray(im) for im in valid]
        obj.margin = pitch.margins(a, raw, spec, radius_scale=2)
        if obj.margin is None or obj.ratio is None:
            return None
        features = [f for im in raw for f, _, _ in pitch.describe(im, obj.margin)]
        if len(features) < 5:
            return None
        obj.bank = pitch.transform(features)
        obj.net = contrast(obj.bank, seed) if control else None
        obj.limits = np.max([obj.rank(im)[1] for im in held], 0)
        obj.faint = max(faint.inspect(im, obj.margin)[0] for im in raw + held)
        obj.ridge = max(ridge.peak(im, obj.margin)[0] for im in raw + held)
        return obj

    def rank(self, im):
        rows = pitch.describe(im, self.margin)
        if not rows:
            return rows, [0.0, 0.0], [0, 0]
        q = np.array([row[0] for row in rows])
        scores = np.stack(
            [
                pitch.distances(q, self.bank),
                self.net(pitch.transform(q))
                if self.net is not None
                else np.zeros(len(q)),
            ]
        )
        return rows, scores.max(1), scores.argmax(1)

    def options(self, image):
        im = gray(image)
        rows, scores, ids = self.rank(im)
        for key, v, i, t in zip(
            ("nearest", "net"), scores, ids, self.limits, strict=True
        ):
            if v <= t:
                continue
            masks = pitch.outline(im, rows, i, self.ratio)
            if masks is not None:
                for j, m in enumerate(masks):
                    yield key + str(j), (float(v / max(t, 1e-6)), m)
        v, masks = faint.inspect(im, self.margin)
        if v > self.faint:
            for j, m in enumerate(masks):
                yield "faint" + str(j), (float(v / max(self.faint, 1)), m)
        v, row = ridge.peak(im, self.margin)
        if v > self.ridge:
            for j, m in enumerate(ridge.outline(im, row)):
                yield "ridge" + str(j), (float(v / max(self.ridge, 1)), m)


def select(prior, options):
    if "ridge1" in options and prior < options["ridge1"][1]:
        return "ridge1"
    if prior:
        return None
    nearest = options.get("nearest1", (0, 0))[0]
    faint = options.get("faint1", (0, 0))[0]
    if nearest > 2 or (nearest > 1 and faint > 1):
        return "nearest1"
    if faint > 1.5:
        return "faint1"
    return None


class TextureReview:
    def __init__(self, prior, model):
        self.prior = prior
        self.model = model

    @classmethod
    def learn(cls, train, valid, seed):
        from .shared_mobile_edges import MobileEdgeReview

        prior = MobileEdgeReview.learn(train, valid, seed)
        model = (
            Period.learn(train, valid, seed, control=False)
            if prior.model is not None
            else None
        )
        return cls(prior, model)

    def predict(self, image):
        prior = self.prior.predict(image)
        if self.model is None:
            return prior
        options = dict(self.model.options(image))
        key = select(prior.sum(), {k: (s, m.sum()) for k, (s, m) in options.items()})
        return prior if key is None else options[key][1]
