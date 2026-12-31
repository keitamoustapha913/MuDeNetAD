"""Learn fine breaks in the space separating recurring material regions."""

import cv2 as cv
import numpy as np
import torch

from .materials import compartments


def separation(parts):
    if len(parts) < 2:
        return None
    gap = np.sort(
        [cv.distanceTransform((~p).astype("B"), cv.DIST_L2, 5) for p in parts], axis=0
    )
    mask = (gap[0] > 0) & (gap[1] < np.sqrt(parts[0].size) * 0.1)
    return mask if mask.any() else None


def feats(im):
    g = cv.cvtColor(im, cv.COLOR_BGR2GRAY).astype("f")
    a = [im.astype("f") / 64 - 3]
    for n in (3, 7, 15):
        d = cv.blur(g, (n, n)) - g
        a.extend(
            [
                ((cv.blur(im, (n, n)).astype("f") - im) / 20),
                cv.blur(np.abs(d), (n, n))[..., None] / 10,
            ]
        )
    return np.dstack(a)


def artificial(p, rng):
    n = len(p)
    t = np.zeros((n, n), "f")
    a = rng.uniform(-np.pi, np.pi)
    r = rng.uniform(5, 16)
    axis = np.array([np.cos(a), np.sin(a)])
    line = n / 2 + np.linspace(-r, r, 7)[:, None] * axis + rng.normal(0, 1.3, (7, 2))
    cv.polylines(t, [line.round().astype("i")], False, 1, int(rng.integers(1, 4)))
    dark = cv.GaussianBlur(t, (9, 9), rng.uniform(0.5, 1.6))
    bright = np.roll(dark, rng.integers(2, 5), axis=int(rng.integers(2)))
    out = (
        p.astype("f")
        - dark[..., None] * rng.uniform(40, 150)
        + bright[..., None] * rng.uniform(0, 65)
    )
    return np.uint8(np.clip(out, 0, 255)), dark


def learn(train, mask, seed):
    rng = np.random.default_rng(seed)
    points = np.argwhere(mask)
    pos = []
    neg = []
    for j in range(1200):
        a, b = np.clip(points[rng.integers(len(points))], 20, np.array(mask.shape) - 20)
        p = train[j % len(train), a - 20 : a + 20, b - 20 : b + 20]
        f = feats(p)[5:-5, 5:-5].reshape(900, -1)
        neg.append(f[np.r_[rng.integers(900, size=24), np.argsort(f[:, 8])[-16:]]])
        q, t = artificial(p, rng)
        pos.append(feats(q)[t > 0.28][:40])
    X, Y = [torch.tensor(np.concatenate(v)) for v in (neg, pos)]
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        nn = torch.nn
        net = nn.Sequential(
            nn.Linear(X.shape[1], 32),
            nn.SiLU(),
            nn.Linear(32, 16),
            nn.SiLU(),
            nn.Linear(16, 1),
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.004)
        for _ in range(900):
            loss = sum(
                nn.functional.softplus(
                    sign * net(Z[torch.randint(len(Z), (384,))])
                ).mean()
                for sign, Z in [(1, X), (-1, Y)]
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net.eval()


def outline(field):
    if field.max() <= 0:
        return np.zeros(field.shape, bool)
    peak = np.unravel_index(field.argmax(), field.shape)
    _, cc = cv.connectedComponents((field > field.max() * 0.25).astype("B"))
    return cc == cc[peak]


def fit_images(train, valid):
    _, parts = compartments(train)
    mask = separation(parts)
    if mask is None or min(mask.shape) < 40:
        return None
    x, y, w, h = cv.boundingRect(mask.astype("B"))
    crop = np.s_[y : y + h, x : x + w]
    m = mask[crop]
    nets = [learn(train, mask, s) for s in (42, 7)]

    @torch.no_grad()
    def field(im):
        inp = torch.from_numpy(feats(im[crop])[m])
        z = np.zeros(m.shape, "f")
        z[m] = np.mean([net(inp).flatten().numpy() for net in nets], axis=0)
        return cv.blur(z.clip(0, 8), (13, 13))

    fields = np.stack([field(im) for im in train])
    center = fields.mean(0)
    scale = 1 + fields.std(0)

    def peaks(f):
        return f.max(), ((f - center) / scale).max()

    limits = np.maximum(
        np.max([peaks(f) for f in fields], 0),
        np.max([peaks(field(im)) for im in valid], 0),
    )

    def predict(image, prior, *, normalize=True):
        if prior.any():
            return prior
        f = field(image)
        if peaks(f)[int(normalize)] <= limits[int(normalize)]:
            return prior
        out = prior.copy()
        out[crop] = outline((f - center) / scale if normalize else f)
        return out

    return predict
