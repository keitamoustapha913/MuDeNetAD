"""Predict local color spread across thin components from their opposite flanks."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch

from .bridge import ends
from .bridge_surface import strip
from .discovery import feature_modes


def follow(image, bridge):
    im = bridge.orient(image)
    return strip(im, ends(im, bridge.cut), bridge)


def color(obs):
    return np.median(obs, axis=(0, 1))


def spread(obs):
    return obs.max(2).astype("f") - obs.min(2)


def features(obs):
    w = obs.shape[1]
    d = max(1, w // 4)
    smoothed = cv.blur(spread(obs), (1, w))
    a, b = smoothed[:, : -2 * d], smoothed[:, 2 * d :]
    target = smoothed[:, d:-d]
    profile = np.median(target, axis=0)
    return np.stack([a, b, np.broadcast_to(profile, target.shape)], axis=-1), target


def train_models(samples, seed):
    rng = np.random.default_rng(seed)
    rows = []
    for obs in samples:
        x, y = features(obs)
        edge = 2 * obs.shape[1]
        ids = rng.integers(edge, len(obs) - edge, 64)
        rows.append(np.column_stack([x[ids].reshape(-1, 3), y[ids].flatten()]))
    data = np.vstack(rows) / 255
    linear = np.linalg.lstsq(
        np.c_[data[:, :3], np.ones(len(data))], data[:, 3], rcond=None
    )[0].astype("f")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        nn = torch.nn
        net = nn.Sequential(nn.Linear(3, 24), nn.SiLU(), nn.Linear(24, 1))
        opt = torch.optim.AdamW(net.parameters(), lr=0.01)
        a = torch.from_numpy(data)
        for _ in range(500):
            b = a[torch.randint(len(a), (512,))]
            loss = (net(b[:, :3])[:, 0] - b[:, 3]).square().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    return linear, net.eval()


@dataclass
class Section:
    bridge: object
    centers: np.ndarray
    linear: np.ndarray
    net: torch.nn.Module
    limits: np.ndarray
    shared: bool = False

    def group(self, obs):
        return np.linalg.norm(self.centers - color(obs), axis=1).argmin()

    @torch.no_grad()
    def maps(self, obs):
        x, y = features(obs)
        direct = x[:, :, :2].mean(2)
        if self.shared:
            # Same inputs as the frame predictor, using the local cross-section.
            w = obs.shape[1]
            d = max(1, w // 4)
            bright = cv.blur(obs.max(2).astype("f"), (1, w))
            local = (bright[:, : -2 * d] + bright[:, 2 * d :]) * 0.5
            x = np.stack([direct, local, bright[:, d:-d]], axis=-1)
            x = self.net.inputs(x / 255) * 255
        linear = x @ self.linear[:3] + 255 * self.linear[3]
        neural = self.net(torch.from_numpy(x / 255))[..., 0].numpy() * 255
        scores = np.stack([direct, linear, neural]) - y
        margin = 2 * obs.shape[1]
        scores[:, :margin] = scores[:, -margin:] = 0
        return scores

    @classmethod
    def fit(cls, bridge, train, val, seed, *, shared=None):
        colors = np.stack([color(o) for o in train])
        labels = feature_modes(colors, seed)
        centers = np.stack(
            [np.median(colors[labels == i], axis=0) for i in np.unique(labels)]
        )
        model = cls(
            bridge,
            centers,
            *(train_models(train, seed) if shared is None else shared),
            np.zeros((len(centers), 3)),
            shared is not None,
        )
        for obs in (*train, *val):
            i = model.group(obs)
            model.limits[i] = np.maximum(model.limits[i], model.maps(obs).max((1, 2)))
        return model

    names = (
        "section_pooled",
        "section_flanks",
        "section_linear",
        "section_neural",
        "section_agreement",
    )

    @classmethod
    def learn(cls, visible, train, val, seed, *, shared=None):
        if visible is None:
            return None
        bridge = visible.bridge

        def observations(images):
            return [
                r[2]
                for im in images
                if (r := follow(im, bridge)) is not None and usable(r[2])
            ]

        a, b = observations(train), observations(val)
        if not a or not b:
            return None
        return cls.fit(bridge, a, b, seed, shared=shared)

    def options(self, image, prior):
        keep = [prior] * len(self.names)
        if prior.any():
            return keep
        row = follow(image, self.bridge)
        if row is None or not usable(row[2]):
            return keep
        left, path, obs = row
        maps = self.maps(obs)
        direct, linear, neural = maps / self.limits[
            self.group(obs), :, None, None
        ].clip(min=1e-6)
        pooled = maps[0] / max(self.limits[:, 0].max(), 1e-6)
        results = []
        for field in (pooled, direct, linear, neural, np.minimum(direct, neural)):
            if field.max() <= 1:
                results.append(prior)
                continue
            result = np.zeros_like(prior)
            oriented = result.T if self.bridge.axis else result
            draw(oriented, left, path, obs, field)
            results.append(result)
        return results


def usable(obs):
    return obs.shape[1] >= 3 and len(obs) > 4 * obs.shape[1]


def draw(result, left, path, obs, field):
    """Trace an unsaturated patch in strip coordinates and place it back."""
    w = obs.shape[1]
    along, across = np.unravel_index(field.argmax(), field.shape)
    across += max(1, w // 4)
    chroma = spread(obs)
    loss = np.median(chroma, 0) - cv.blur(chroma, (1, 3))
    if loss[along, across] <= 0:
        return
    local = (np.abs(np.arange(len(obs)) - along) <= 2 * w)[:, None]
    active = local & (loss > loss[along, across] / 4)
    _, labels = cv.connectedComponents(active.astype("B"))
    x, y = np.nonzero(labels == labels[along, across])
    rows = np.rint(path[x]).astype(int) + y - w // 2
    result[rows.clip(0, result.shape[0] - 1), left + x] = True
