"""Estimate local darkening in material compartments from healthy examples."""

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .materials import compartments


def reduce_image(im):
    return (
        cv.resize(
            im, (im.shape[1] // 4, im.shape[0] // 4), interpolation=cv.INTER_AREA
        ).astype("f")
        / 255
    )


def fit(bank, typical, seed):
    torch.manual_seed(seed)
    net = nn.Sequential(
        nn.Conv2d(6, 12, 3, padding=1),
        nn.SiLU(),
        nn.Conv2d(12, 12, 3, padding=1),
        nn.SiLU(),
        nn.Conv2d(12, 12, 3, padding=1),
        nn.SiLU(),
        nn.Conv2d(12, 1, 1),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    rng = np.random.default_rng(seed)
    y, x = torch.meshgrid(torch.arange(32), torch.arange(32), indexing="ij")
    for _ in range(420):
        indices = rng.integers(
            [len(bank), bank.shape[1] - 31, bank.shape[2] - 31], size=(24, 3)
        )
        obs = torch.from_numpy(
            np.stack([bank[i, a : a + 32, b : b + 32] for i, a, b in indices])
        )
        ref = torch.from_numpy(
            np.stack([typical[a : a + 32, b : b + 32] for _, a, b in indices])
        )
        u, v, w, h, d = torch.rand(5, 24, 1, 1)
        radius = ((y - 32 * u) / (2 + w * 10)) ** 2 + ((x - 32 * v) / (2 + h * 10)) ** 2
        mask = (1.5 - radius).clip(0, 1)
        mask[:6] = 0
        altered = obs * (1 - mask * (0.25 + 0.6 * d))[..., None]
        pred = net(torch.cat([altered, ref], 3).permute(0, 3, 1, 2) * 3 - 1)[:, 0]
        loss = nn.functional.binary_cross_entropy_with_logits(
            pred, mask, pos_weight=torch.tensor(3.0)
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


class Dimming:
    @classmethod
    @torch.random.fork_rng(devices=[])
    def learn(cls, train, valid, seed, control=True):
        _, cells = compartments(train)
        if len(cells) < 2:
            return None
        self = cls()
        bank = np.stack([reduce_image(im) for im in train])
        self.mean = bank.mean(0)
        self.net = fit(bank, self.mean, seed) if control else None
        self.cells = [
            cv.resize(
                m.astype("B"), self.mean.shape[1::-1], interpolation=cv.INTER_NEAREST
            )
            > 0
            for m in cells
        ]
        self.limits = np.maximum(0.01, np.max([self.peaks(im)[1] for im in valid], 0))
        return self

    @torch.no_grad()
    def peaks(self, im):
        x = reduce_image(im)
        z = torch.from_numpy(np.dstack([x, self.mean])).permute(2, 0, 1)[None]
        net = (
            self.net(z * 3 - 1)[0, 0].numpy()
            if self.net is not None
            else np.zeros(x.shape[:2], "f")
        )
        gray = x.mean(2)
        ref = self.mean.mean(2)
        fields = [
            cv.blur(net, (3, 3)),
            1 - cv.blur(gray, (5, 5)) / cv.blur(ref, (5, 5)).clip(0.05),
            1 - cv.blur(gray, (9, 9)) / cv.blur(ref, (9, 9)).clip(0.05),
        ]
        g = x.max(2)
        for k in (5, 9):
            avg = cv.blur(g, (k, k))
            context = cv.blur(g, (k * 3, k * 3))
            fields.extend([1 - avg, context - avg, 1 - avg / context.clip(0.05)])
        return fields, np.array([[f[m].max() for m in self.cells] for f in fields])

    def options(self, im):
        fields, peaks = self.peaks(im)
        for i, j in zip(*np.where(peaks > self.limits), strict=True):
            f = fields[i]
            m = self.cells[j]
            y, x = np.unravel_index(np.where(m, f, -np.inf).argmax(), f.shape)
            for k, frac in enumerate([0.5, 0.65, 0.8, 0.9]):
                if i in (3, 6):
                    cutoff = 1 - (1 - peaks[i, j]) * (2 - frac)
                else:
                    cutoff = frac * peaks[i, j]
                _, cc = cv.connectedComponents(np.uint8(m & (f > cutoff)))
                mask = (
                    cv.resize(
                        (cc == cc[y, x]).astype("B"),
                        im.shape[1::-1],
                        interpolation=cv.INTER_NEAREST,
                    )
                    > 0
                )
                yield f"{i}_{j}_{k}", (float(peaks[i, j] / self.limits[i, j]), mask)


def select(prior, options, method="selected"):
    if method in ("net", "relative"):
        index = "0" if method == "net" else "2"
        keys = [
            k
            for k, (_, area) in options.items()
            if k.startswith(index + "_") and k.endswith("_1") and 2 * area < prior
        ]
        return max(keys, key=lambda k: options[k][0], default=None)
    for cell in sorted({k.split("_")[1] for k in options}):

        def read(i, cell=cell):
            return options.get(f"{i}_{cell}_0", (0, 0))

        if not prior and read(3)[0] > 1.05 and read(5)[0] > 1.1:
            return f"5_{cell}_1"
        ratio, area = read(2)
        if ratio > 1.05 and min(read(3)[1], read(6)[1]) > area / 3 and prior > 2 * area:
            return f"2_{cell}_1"
    return None


class DimmingReview:
    def __init__(self, prior, model):
        self.prior = prior
        self.model = model

    @classmethod
    def learn(cls, train, valid, seed):
        from .shared_section import SectionReview

        return cls(
            SectionReview.learn(train, valid, seed),
            Dimming.learn(train, valid, seed, control=False),
        )

    def predict(self, image):
        prior = self.prior.predict(image)
        if self.model is None:
            return prior
        options = dict(self.model.options(image))
        key = select(prior.sum(), {k: (s, m.sum()) for k, (s, m) in options.items()})
        return prior if key is None else options[key][1]
