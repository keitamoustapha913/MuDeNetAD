"""Discover separated supports using a learned whole-image versus border contrast."""

from dataclasses import dataclass
from itertools import chain

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .bridge import Bridge, ends
from .site_span_texture import SpanTexture


@dataclass
class BorderResponse:
    table: np.ndarray

    @classmethod
    def learn(cls, train, seed, *, centered=False, cap=1):
        sample = train[:, ::4, ::4]
        h, w = sample.shape[1:3]
        y, x = np.indices((h, w))
        border = np.minimum.reduce([y, x, h - 1 - y, w - 1 - x]) < max(
            1, min(h, w) // 16
        )
        whole = torch.from_numpy(sample.reshape(-1, 3).copy()).float() / 128 - 1
        edge = torch.from_numpy(sample[:, border].reshape(-1, 3)).float() / 128 - 1
        if centered:
            whole -= whole.mean(1, keepdim=True)
            edge -= edge.mean(1, keepdim=True)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            net = nn.Sequential(
                nn.Linear(3, 24),
                nn.SiLU(),
                nn.Linear(24, 16),
                nn.SiLU(),
                nn.Linear(16, 1),
            )
            optimizer = torch.optim.AdamW(net.parameters(), lr=0.02)
            for _ in range(500):
                a = whole[torch.randint(len(whole), (1024,))]
                b = edge[torch.randint(len(edge), (1024,))]
                loss = (
                    nn.functional.softplus(-net(a)).mean()
                    + nn.functional.softplus(net(b)).mean()
                )
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            with torch.no_grad():
                colors = torch.cartesian_prod(*[torch.arange(32.0) * 8 + 3.5] * 3)
                features = (
                    (colors - colors.mean(1, keepdim=True)) / 128
                    if centered
                    else colors / 128 - 1
                )
                logits = net(features).flatten().numpy()
        return cls(np.uint8(np.clip(logits * 255 / cap, 0, 255)))

    def __call__(self, image):
        b, g, r = cv.split(image.astype(np.int32) >> 3)
        return self.table[1024 * b + 32 * g + r]


def reach(bridge, image):
    """Farthest support center on each side of the learned axis."""
    oriented = bridge.orient(image)
    boxes = ends(oriented, bridge.cut, bridge.response)
    middle = oriented.shape[1] / 2
    offsets = [x + w / 2 - middle for x, _, w, _ in boxes]
    return np.array([-min([0, *offsets]), max([0, *offsets])])


@dataclass
class BorderLink:
    bridge: Bridge
    minimum: np.ndarray
    texture: SpanTexture | None = None

    @classmethod
    def learn(cls, train, validation, seed, *, mode="centered"):
        if len(train) < 8 or not len(validation):
            return None
        if mode not in ("chroma", "border", "centered", "centered_low", "border_high"):
            raise ValueError(f"Unknown foreground mode {mode}")
        kwargs = {}
        if mode != "chroma":
            kwargs["response"] = BorderResponse.learn(
                train,
                seed,
                centered=mode.startswith("centered"),
                cap=4 if mode in ("centered", "border_high") else 1,
            )
        bridge = Bridge.learn(train, validation, seed, **kwargs)
        if bridge is None:
            return None
        minimum = np.min([reach(bridge, im) for im in chain(train, validation)], axis=0)
        return cls(bridge, minimum)

    def options(self, image):
        options = self.bridge.options(image)
        local = next(iter(options.values()), np.zeros(image.shape[:2], bool))
        if "missing" in options and self.texture is not None:
            local = self.texture.refine(self.bridge, image, local)
        # Neither expected side is occupied. No single end explains the fault.
        global_fault = (reach(self.bridge, image) < self.minimum).all()
        return {
            "link_local": local,
            "link": np.ones_like(local) if global_fault else local,
        }

    def predict(self, image):
        return self.options(image)["link"]
