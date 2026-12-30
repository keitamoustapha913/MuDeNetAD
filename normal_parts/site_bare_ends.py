"""Learn when both ends of a shortened span look like the normally free end."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch

from .extent_dense import teachers
from .extent_sets import proposals
from .site_partial_component import broad_warning


def shortened(im, span):
    scale = span.dense[3]
    sizes = span.limits[0] * scale / 10
    return shortened_rows(proposals(im), sizes, scale)


def shortened_rows(r, sizes, scale):
    ok = (
        (np.abs(r[:, :1] - (sizes - 1.6 * scale)).min(1) < scale * 0.6)
        & (r[:, 1] > scale * 0.65)
        & (r[:, 1] < scale * 1.35)
    )
    r = r[ok]
    d = np.stack([np.cos(r[:, 4]), np.sin(r[:, 4])], 1)
    return np.stack((r[:, 2:4] - r[:, :1] * d / 2, r[:, 2:4] + r[:, :1] * d / 2), 1)


def endpoints(im, pairs, scale):
    gray = cv.cvtColor(im, cv.COLOR_BGR2GRAY)
    y, x = np.mgrid[-18:19, -24:25]
    p, q = pairs.reshape(-1, 2), pairs[:, ::-1].reshape(-1, 2)
    u = (q - p) / np.linalg.norm(q - p, axis=1)[:, None]
    grid = (
        p[:, None, None]
        + (
            x[..., None] * u[:, None, None]
            + y[..., None] * u[:, None, None, ::-1] * [1, -1]
        )
        * scale
        / 10
    )
    return (
        cv.remap(
            gray, grid.reshape(-1, 49, 2).astype("f"), None, cv.INTER_LINEAR
        ).reshape(-1, 2, 37, 49)
        if len(p)
        else np.zeros((0, 2, 37, 49), "uint8")
    )


def examples(images, span):
    scale = span.dense[3]
    samples = []
    neg = []
    for im in images:
        candidates = shortened(im, span)
        if len(candidates):
            neg.extend(endpoints(im, candidates, scale))
        pairs = teachers(im, span.limits[0] * scale / 10)
        if pairs is None:
            continue
        p, q = pairs[:, 0], pairs[:, 1]
        p = p + (q - p) / np.linalg.norm(q - p, axis=1)[:, None] * scale * 1.6
        samples.extend(endpoints(im, np.stack([p, q], 1), scale))
    if not samples or not neg:
        return None
    return np.stack(samples), np.stack(neg)


def normalize(x):
    return (x - x.mean((2, 3), keepdim=True)) / (0.06 + x.std((2, 3), keepdim=True))


def fit(pos, neg, seed):
    from torch import nn

    a, b = [torch.from_numpy(u).float() / 128 - 1 for u in (pos, neg)]
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = nn.Sequential(
            nn.Conv2d(1, 8, 5, 2),
            nn.SiLU(),
            nn.Conv2d(8, 16, 3, 2),
            nn.SiLU(),
            nn.Flatten(),
            nn.Linear(16 * 3 * 5, 32),
            nn.SiLU(),
            nn.Linear(32, 1),
        )
        opt = torch.optim.AdamW(model.parameters(), lr=0.002)
        for _ in range(300):
            p = a[torch.randint(len(a), (32,))].clone()
            x = torch.cat([p, b[torch.randint(len(b), (32,))]])
            theta = torch.eye(2, 3)[None].repeat(len(x), 1, 1)
            theta[:, :, 2] = torch.rand(len(x), 2) * 0.2 - 0.1
            x = nn.functional.grid_sample(
                x,
                nn.functional.affine_grid(theta, x.shape, align_corners=False),
                align_corners=False,
                padding_mode="border",
            )
            z = model(
                normalize(x.flatten(0, 1).unsqueeze(1))[:, :, 9:28, 12:37]
            ).reshape(-1, 2)
            loss = (
                nn.functional.softplus(-z[:32, 1]).mean()
                + nn.functional.softplus(z[:32, 0]).mean()
                + nn.functional.softplus(z[32:].mean(1)).mean()
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model.eval()


@torch.no_grad()
def scores(net, patches):
    x = torch.from_numpy(patches).float() / 128 - 1
    return (
        net(normalize(x.flatten(0, 1).unsqueeze(1))[:, :, 9:28, 12:37])
        .reshape(-1, 2)
        .mean(1)
        .numpy()
    )


def consensus(pairs, values, scale):
    """Require two distinct proposals supporting approximately the same endpoints."""
    if len(pairs) < 2:
        return -np.inf, None
    distances = np.linalg.norm(pairs[:, None] - pairs, axis=3).max(2)
    agree = np.triu(distances < 0.5 * scale, 1)
    if not agree.any():
        return -np.inf, None
    support = np.where(agree, np.minimum(values[:, None], values), -np.inf)
    i, j = np.unravel_index(support.argmax(), support.shape)
    return float(support[i, j]), (pairs[i] + pairs[j]) / 2


def outline(shape, pair, scale, width):
    """Either end may have lost the attachment. Show both possible locations."""
    mask = np.zeros(shape, "uint8")
    for p, q in (pair, pair[::-1]):
        axis = (p - q) / np.linalg.norm(p - q)
        side = axis[::-1] * [1, -1] * width / 2
        end = p + 1.6 * scale * axis
        polygon = np.stack((p - side, p + side, end + side, end - side))
        cv.fillConvexPoly(mask, np.rint(polygon).astype("int32"), 1)
    return mask.astype(bool)


@dataclass
class BareEnds:
    net: torch.nn.Module
    limit: float
    width: float
    profile: "EndProfile | None" = None

    @classmethod
    def learn(cls, span, train, validation, seed, end_profile=False):
        if span is None:
            return None
        data = examples(train, span)
        if data is None:
            return None
        scale = span.dense[3]
        width = (
            np.median([p[:, :10].sum(0).mean() for p in span.dense[-1]]) * scale / 20
        )
        model = cls(fit(*data, seed), 0.0, float(width))
        if end_profile:
            model.profile = EndProfile.learn(data[0], seed)
        for im in validation:
            score, _ = model.match(span, im)
            model.limit = max(model.limit, score)
        return model

    def match(self, span, image):
        pairs = shortened(image, span)
        if len(pairs) < 2:
            return -np.inf, None
        scale = span.dense[3]
        patches = endpoints(image, pairs, scale)
        return consensus(pairs, scores(self.net, patches), scale)

    def predict(self, inventory, image, prior):
        compact = inventory.compact
        if not broad_warning(compact, prior):
            return prior
        score, pair = self.match(inventory.span, image)
        if score <= self.limit:
            return prior
        return outline(prior.shape, pair, inventory.span.dense[3], self.width)


def profiles(patches):
    """Eight brightness measurements from outside the endpoint into the shaft."""
    x = torch.tensor(patches[..., 10:27, 8:40], dtype=torch.float32) / 128 - 1
    return x.mean(-2).reshape(-1, 8, 4).mean(-1)


@dataclass
class EndProfile:
    net: torch.nn.Module
    limit: float

    @classmethod
    def learn(cls, healthy, seed):
        from torch import nn

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            x = profiles(healthy)
            net = nn.Sequential(nn.Linear(8, 16), nn.SiLU(), nn.Linear(16, 1))
            opt = torch.optim.AdamW(net.parameters(), lr=0.01)
            for _ in range(250):
                z = net(x).reshape(-1, 2)
                loss = (
                    nn.functional.softplus(z[:, 0]).mean()
                    + nn.functional.softplus(-z[:, 1]).mean()
                )
                opt.zero_grad()
                loss.backward()
                opt.step()
            with torch.no_grad():
                tips = net(x).reshape(-1, 2)[:, 1].numpy()
            return cls(net.eval(), float(np.percentile(tips, 5)))

    @torch.no_grad()
    def predict(self, bare, span, image, prior):
        if not prior.any():
            return prior
        score, pair = bare.match(span, image)
        if score <= bare.limit:
            return prior
        scale = span.dense[3]
        mask = outline(prior.shape, pair, scale, bare.width)
        # Keep localized warnings. Require overlap equivalent to half of one end.
        area = mask.sum()
        if prior.sum() <= area or (prior & mask).sum() <= area / 4:
            return prior
        patches = endpoints(image, pair[None], scale)
        if self.net(profiles(patches)).min().item() <= self.limit:
            return prior
        return mask
