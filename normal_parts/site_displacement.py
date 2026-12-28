"""Use surrounding appearance to distinguish displaced parts from identity conflicts."""

import numpy as np
import torch

from .data import translate
from .mode_tracks import locate
from .site_inset import aligned, put


def observe(blend, im):
    imprint = blend.imprint
    view, shift, z = aligned(im, imprint.inner.obj)
    matches = [
        locate(view, ref, imprint.inner.part.box, global_search=True)
        for ref in imprint.bank[0]
    ]
    label = int(np.argmax([m[2] for m in matches]))
    x, y, score = matches[label]
    return np.median(z[blend.core], axis=0), label, (int(x), int(y)), score, shift


def predictors(colors, labels, seed):
    x = torch.tensor(np.asarray(colors), dtype=torch.float32)
    y = torch.tensor(labels, dtype=torch.long)
    mean, scale = x.mean(0), x.std(0).clamp_min(1)
    x = (x - mean) / scale
    count = int(y.max()) + 1
    nets = []
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        for hidden in (False, True):
            net = (
                torch.nn.Sequential(
                    torch.nn.Linear(3, 12), torch.nn.SiLU(), torch.nn.Linear(12, count)
                )
                if hidden
                else torch.nn.Linear(3, count)
            )
            opt = torch.optim.AdamW(net.parameters(), lr=0.04)
            for _ in range(200):
                loss = torch.nn.functional.cross_entropy(net(x), y)
                opt.zero_grad()
                loss.backward()
                opt.step()
            nets.append(net.eval())
    return mean, scale, nets


class Displacement:
    names = ("displacement_position", "displacement_linear", "displacement_neural")

    @classmethod
    def learn(cls, blend, train, val, seed):
        if blend is None or len(blend.imprint.bank[0]) < 2:
            return None
        self = cls()
        self.blend = blend
        rows = [observe(blend, im) for im in train]
        colors, labels, *_ = zip(*rows)
        if len(set(labels)) != len(blend.imprint.bank[0]):
            return None
        self.mean, self.scale, self.nets = predictors(colors, labels, seed)
        self.mask, self.pad = blend.imprint.outline
        self.envelope = np.zeros_like(blend.material, dtype=bool)
        rows.extend(observe(blend, im) for im in val)
        positions = np.array([r[2] for r in rows])
        self.low, self.high = positions.min(0), positions.max(0)
        self.floor = min(r[3] for r in rows)
        for point in positions:
            self.envelope |= self.footprint(point)
        return self

    def footprint(self, point):
        x, y = point
        return put(self.envelope.shape, self.mask, x - self.pad, y - self.pad)

    @torch.no_grad()
    def identities(self, color):
        x = (torch.as_tensor(color, dtype=self.mean.dtype) - self.mean) / self.scale
        return [net(x).argmax(-1).numpy() for net in self.nets]

    def options(self, im, prior):
        keep = [prior] * len(self.names)
        if prior.sum() < self.blend.material.sum():
            return keep
        color, label, point, score, shift = observe(self.blend, im)
        if score < self.floor or np.all((self.low <= point) & (point <= self.high)):
            return keep
        local = self.envelope | self.footprint(point)
        mask = translate(local.astype("B"), tuple(-v for v in shift)) > 0
        if not (prior & mask).any():
            return keep
        return [mask] + [mask if i == label else prior for i in self.identities(color)]
