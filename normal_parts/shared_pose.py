"""Align local appearance to its dominant orientation before comparison."""

import cv2 as cv
import numpy as np
import torch
from torch import nn


def gray(im):
    return cv.resize(
        cv.cvtColor(im, cv.COLOR_BGR2GRAY),
        None,
        fx=0.5,
        fy=0.5,
        interpolation=cv.INTER_AREA,
    ).astype("f")


def encode(im, area, aligned=True):
    g = gray(im)
    x = cv.Sobel(g, -1, 1, 0)
    y = cv.Sobel(g, -1, 0, 1)

    def smooth(a):
        return cv.GaussianBlur(a, (19, 19), 4)

    theta = 0.5 * np.arctan2(smooth(2 * x * y), smooth(x * x - y * y))
    if not aligned:
        theta.fill(0)
    a, b = np.cos(theta), np.sin(theta)
    flip = a * smooth(x) + b * smooth(y) < 0
    a[flip] *= -1
    b[flip] *= -1
    active = (cv.dilate(g, np.ones((5, 5), "B")) > 90) & area
    i, j = np.where(active[::2, ::2])
    u, v = a[2 * i, 2 * j, None], b[2 * i, 2 * j, None]
    r, s = np.mgrid[-4:5, -4:5].astype("f").reshape(2, -1) * 2
    mx = np.float32(2 * j[:, None] + r * u - s * v)
    my = np.float32(2 * i[:, None] + r * v + s * u)
    blurred = cv.GaussianBlur(g, (5, 5), 0.85)
    b, _c, d = cv.split(
        cv.resize(im, g.shape[::-1], interpolation=cv.INTER_AREA).astype("f")
    )
    texture = cv.blur(abs(g - blurred), (3, 3))
    color = cv.blur(b - d, (5, 5))
    if len(i) == 0:
        return (i, j), np.empty((0, 243), dtype="f")
    f = np.concatenate(
        [
            cv.remap(t, mx, my, cv.INTER_LINEAR)
            for t in (blurred, texture * 5, color * 4)
        ],
        axis=1,
    )
    return (i, j), f


class Memory:
    def __init__(self, train, aligned=True):
        self.aligned = aligned
        g = np.stack([gray(im) for im in train])
        self.area = cv.erode(np.uint8(g.mean(0) > 32), np.ones((29, 29), "B")) > 0
        self.area &= cv.blur((g > 150).mean(0).astype("f"), (29, 29)) < 0.13
        a = np.concatenate([encode(im, self.area, aligned)[1][::4] for im in train])

        self.bank = a
        if len(a) < 3:
            return
        self.w = np.linalg.eigh(np.cov(a.T))[1][:, -28:].astype("f")
        self.a = a @ self.w
        cv.setRNGSeed(42)
        self.index = cv.flann_Index(self.a, {"algorithm": 1, "trees": 2})

    @torch.random.fork_rng(devices=[])
    def train(self, seed):
        torch.manual_seed(seed)
        self.net = nn.Sequential(
            nn.Linear(243, 96),
            nn.SiLU(),
            nn.Linear(96, 28),
            nn.Linear(28, 96),
            nn.SiLU(),
            nn.Linear(96, 243),
        )
        x = torch.from_numpy(self.bank) / 128
        opt = torch.optim.AdamW(self.net.parameters(), lr=0.003)
        for _ in range(1600):
            a = x[torch.randint(len(x), (128,))]
            noisy = a + 0.1 * torch.randn_like(a)
            loss = (self.net(noisy) - a).square().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()

        with torch.no_grad():
            self.encoder = self.net[:3]
            self.codes = torch.cat([self.encoder(t) for t in x.split(4096)]).numpy()
            cv.setRNGSeed(42)
            self.learned = cv.flann_Index(self.codes, {"algorithm": 1, "trees": 2})

    @torch.no_grad()
    def maps(self, im):
        idx, f = encode(im, self.area, self.aligned)
        field = np.zeros(self.area[::2, ::2].shape, "f")
        error = field.copy()
        latent = field.copy()
        if len(f):
            ids, _ = self.index.knnSearch(f @ self.w, 3, params={"checks": 24})
            d = np.linalg.norm(self.a[ids] - (f @ self.w)[:, None], axis=-1).min(1)
            field[idx] = d
            if hasattr(self, "net"):
                x = torch.from_numpy(f) / 128
                z = self.encoder(x).numpy()
                _, dist = self.learned.knnSearch(z, 3, params={"checks": 24})
                latent[idx] = np.sqrt(dist[:, 0])
                error[idx] = torch.linalg.vector_norm(x - self.net(x), dim=1).numpy()
        return np.stack(
            [cv.blur(m, (w, w)) for m in (field, error, latent) for w in (3, 7, 13)]
        )

    def calibrate(self, valid):
        self.limit = np.max([self.maps(im).max((1, 2)) for im in valid], 0)

    def proposals(self, im):
        fields = self.maps(im)
        for j, (f, limit) in enumerate(zip(fields, self.limit)):
            peak = f.max()
            if peak <= 0 or limit <= 0 or peak < 0.95 * limit:
                continue
            field = cv.resize(f, im.shape[1::-1])
            for t in (50, 65, 80):
                yield (
                    f"{j}_{t}",
                    (round(float(peak / limit), 5), field > peak * t / 100),
                )


class PoseReview:
    """Optional normal patch comparison after enclosure detection."""

    def __init__(self, prior, model):
        self.prior = prior
        self.model = model

    @classmethod
    def learn(cls, train, valid, seed):
        from .shared_density import ScaleReview

        prior = ScaleReview.learn(train, valid, seed)
        if prior.model is None:
            return cls(prior, None)
        model = Memory(train)
        if len(model.bank) < 3:
            return cls(prior, None)
        model.train(seed)
        model.calibrate(valid)
        return cls(prior, model)

    def proposals(self, image):
        prior = self.prior.predict(image)
        return prior, dict(
            self.model.proposals(image)
        ) if self.model is not None else {}

    def predict(self, image):
        prior, opts = self.proposals(image)
        key = choose(
            int(prior.sum()),
            {k: (score, int(mask.sum())) for k, (score, mask) in opts.items()},
        )
        return prior if key is None else opts[key][1]


def choose(prior, options):
    """Use the neural mask when its extent or the linear comparison supports it."""
    peak, area = options.get("7_65", (0, 0))
    linear = options.get("1_65", (0, 0))[0]
    support = (13 * 4) ** 2
    if peak <= 1:
        return None
    if prior:
        broad = options.get("2_65", (0, 0))[0]
        if min(linear, broad) <= 1.05 or area <= max(support, 1.5 * prior):
            return None
        if area <= 2 * support and min(linear, peak) <= 1.2:
            return None
    elif area <= 2 * support and linear <= 1.05:
        return None
    return "7_65"
