"""Learn which healthy appearance belongs at each automatically grouped site."""

import cv2 as cv
import numpy as np
import torch


def descriptors(im):
    x = cv.resize(im, None, fx=0.5, fy=0.5, interpolation=cv.INTER_AREA).astype("f")
    g = cv.cvtColor(x, cv.COLOR_BGR2GRAY)
    a, b = [cv.Sobel(g, cv.CV_32F, i, 1 - i) / 8 for i in [0, 1]]
    u, v, w = cv.split(x)
    vec = np.stack(
        [
            g,
            w - u,
            v - u,
            g * g,
            a * a,
            b * b,
            a * b,
            abs(g - cv.GaussianBlur(g, (0, 0), 1)),
        ],
        axis=2,
    )
    out = []
    for size in (5, 13, 31):
        f = cv.blur(vec, (size, size))[1::3, 1::3]
        l, c, d, s, xx, yy, xy, hp = np.moveaxis(f, -1, 0)
        out.append(
            np.stack(
                [
                    l,
                    c,
                    d,
                    np.log1p(np.maximum(s - l * l, 0)),
                    np.log1p(xx + yy),
                    np.log1p(np.maximum(xx + yy - np.hypot(xx - yy, 2 * xy), 0)),
                    np.log1p(hp),
                ],
                axis=2,
            )
        )
    return np.concatenate(out, axis=-1)


def group_sites(bank, k, seed):
    a = np.concatenate([bank.mean(0), bank.std(0)], -1).reshape(-1, bank.shape[-1] * 2)
    x = (a - a.mean(0)) / (a.std(0) + 0.001)
    cv.setRNGSeed(seed)
    _, labels, _ = cv.kmeans(x, k, None, (3, 60, 0.001), 4, cv.KMEANS_PP_CENTERS)
    return labels.reshape(bank.shape[1:3])


@torch.random.fork_rng(devices=[])
def train_context(bank, groups, seed, steps=1400):
    torch.manual_seed(seed)
    x = torch.from_numpy(bank).reshape(-1, bank.shape[-1])
    idx = torch.from_numpy(groups.ravel()).long()
    n = int(idx.max()) + 1
    avg = x.mean(0)
    sd = x.std(0).clamp_min(0.01)
    x = (x - avg) / sd
    nn = torch.nn
    net = nn.Sequential(
        nn.Linear(x.shape[1], 64),
        nn.SiLU(),
        nn.Linear(64, 64),
        nn.SiLU(),
        nn.Linear(64, n),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    for _ in range(steps):
        i = torch.randint(len(x), (1024,))
        logits = net(x[i])
        y = idx[i % len(idx)]
        loss = nn.functional.cross_entropy(logits, y)
        opt.zero_grad()
        loss.backward()
        opt.step()

    @torch.no_grad()
    def evaluate(b):
        def one(im):
            z = (torch.from_numpy(im).reshape(-1, len(avg)) - avg) / sd
            y = -net(z).log_softmax(1)[torch.arange(len(idx)), idx]
            return y.numpy().reshape(groups.shape)

        return np.stack([one(im) for im in b])

    return evaluate


class Zone:
    @staticmethod
    def regions(bank, seed):
        return group_sites(bank, 8, seed)

    @classmethod
    def learn(cls, train, valid, seed):
        if not len(train) or not len(valid):
            return None
        bank = np.stack([descriptors(im) for im in train])
        if bank.shape[1] * bank.shape[2] < 8:
            return None
        groups = cls.regions(bank, seed)
        obj = cls()
        obj.groups = groups
        obj.infer = train_context(bank, groups, seed)
        held = obj.infer(np.stack([descriptors(im) for im in valid]))
        obj.limits = np.max([obj.maps(f).max((1, 2)) for f in held], 0)
        # Compare the strongest warning with normal scores at the same site.
        obj.ceiling = np.zeros(groups.shape, "f")
        for f in held:
            np.maximum(obj.ceiling, cv.blur(f, (3, 3)), out=obj.ceiling)
        for x in bank:
            f = obj.infer(x[None])[0]
            np.maximum(obj.ceiling, cv.blur(f, (3, 3)), out=obj.ceiling)
        return obj

    @staticmethod
    def maps(f):
        return np.stack([f, cv.blur(f, (3, 3)), cv.blur(f, (5, 5))])

    def options(self, image):
        vector = descriptors(image)
        if vector.shape[:2] != self.groups.shape:
            raise ValueError("Different spatial grid")
        raw = self.infer(vector[None])[0]
        for key, f, cut in zip(
            ("point", "local", "wide"), self.maps(raw), self.limits, strict=True
        ):
            peak = f.max()
            if peak <= cut:
                continue
            location = np.unravel_index(f.argmax(), f.shape)
            for frac in (0.35, 0.5, 0.65):
                _, cc = cv.connectedComponents((f > peak * frac).astype("B"))
                mask = cc == cc.flat[f.argmax()]
                full = (
                    cv.resize(
                        mask.astype("B"),
                        image.shape[1::-1],
                        interpolation=cv.INTER_NEAREST,
                    )
                    > 0
                )
                yield f"{key}_{frac}", (float(peak / max(cut, 1e-6)), full)
                if key == "local" and frac == 0.35:
                    yield (
                        "site",
                        (float(peak / max(self.ceiling[location], 1e-4)), full),
                    )


class Grid(Zone):
    """Same prediction task with eight fixed rectangles as region labels."""

    @staticmethod
    def regions(bank, seed):
        h, w = bank.shape[1:3]
        y, x = np.indices((h, w))
        return (y * 2 // h) * 4 + x * 4 // w


def supplement(prior, options, margin=3):
    """Preserve existing predictions and require unusually strong local evidence."""
    if prior.any() or "site" not in options:
        return prior
    ratio, mask = options["site"]
    return mask if ratio > margin else prior


class ZoneReview:
    def __init__(self, prior, model):
        self.prior = prior
        self.model = model

    @classmethod
    def learn(cls, train, valid, seed):
        from .shared_stripe import StripeReview

        return cls(
            StripeReview.learn(train, valid, seed), Zone.learn(train, valid, seed)
        )

    def predict(self, image):
        prior = self.prior.predict(image)
        if prior.any() or self.model is None:
            return prior
        return supplement(prior, dict(self.model.options(image)))
