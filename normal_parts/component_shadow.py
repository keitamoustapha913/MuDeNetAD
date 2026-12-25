"""Recognize local darkening in the coordinate system of learned instances."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .patch_origin import appearances
from .rim import segment
from .surface_relief import crops


def samples(data, seed, n=7000):
    """Pair intact patches with irregular local reductions in illumination."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[-16:16, -16:16].astype("f") + 0.5
    clean = []
    damage = []
    for _ in range(n):
        patch = data[rng.integers(len(data))]
        a = rng.uniform(0, np.pi * 2)
        r = np.sqrt(rng.uniform()) * 42
        px, py = np.rint([r * np.cos(a), r * np.sin(a)]).astype(int) + 64
        im = patch[py - 16 : py + 16, px - 16 : px + 16]
        angle = rng.uniform(0, 2 * np.pi)
        u = x * np.cos(angle) + y * np.sin(angle) + rng.uniform(-4, 4)
        v = y * np.cos(angle) - x * np.sin(angle) + rng.uniform(-4, 4)
        rad = rng.uniform(4, 15)
        dist = (
            np.hypot(u, v * rng.uniform(1, 2.3)) / rad
            + cv.resize(rng.standard_normal((7, 7)).astype("f"), (32, 32)) * 0.08
        )
        effect = (1 - dist.clip(0, 1) ** 2) ** rng.uniform(0.4, 2)
        strength = rng.uniform(0.25, 0.9)
        delta = (im.astype("f") - rng.uniform(0, 48)) * strength + rng.normal(0, 10, 3)
        damage.append(np.uint8((im - delta * effect[..., None]).clip(0, 255)))
        clean.append(im)
    return (
        torch.from_numpy(np.stack(clean + damage)).permute(0, 3, 1, 2).float() / 128 - 1
    )


def fit(x, seed, hard, steps=650):
    torch.manual_seed(seed)
    net = nn.Sequential(
        nn.Conv2d(3, 12, 5, 2, 2),
        nn.SiLU(),
        nn.Conv2d(12, 16, 5, 2, 2),
        nn.SiLU(),
        nn.Conv2d(16, 16, 3, 1, 1),
        nn.SiLU(),
        nn.Conv2d(16, 16, 5),
        nn.SiLU(),
        nn.Conv2d(16, 1, 4),
    ).to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    n = len(x) // 2
    for _ in range(steps):
        idx = torch.cat((torch.randint(n, (96,)), torch.randint(n, (32,)) + n))
        z = net(x[idx]).flatten()
        # Each batch has 96 normal examples followed by 32 altered examples.
        a = nn.functional.softplus(z[:96])
        loss = (
            a.topk(32).values.mean() if hard else a.mean()
        ) + nn.functional.softplus(-z[96:]).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


@torch.no_grad()
def field(net, views):
    return net(torch.from_numpy(views).permute(0, 3, 1, 2).float() / 128 - 1)[
        :, 0
    ].numpy()


def maps(net, views):
    return np.stack([cv.blur(z, (3, 3)) for z in field(net, views)])


def interior(size):
    return np.hypot(*(np.indices((size, size)) - (size - 1) / 2)) <= (size - 1) / 2


def limits(scores, types, n):
    peaks = scores[:, interior(scores.shape[-1])].max(1)
    return np.array(
        [peaks[types == k].max() if np.any(types == k) else np.inf for k in range(n)]
    )


@dataclass
class ComponentShadow:
    net: nn.Module
    inventory: object
    radius: float
    held: np.ndarray
    full: np.ndarray

    @classmethod
    def learn(cls, inventory, radius, train, val, rows, seed, *, hard=True):
        def collect(images, rs):
            return np.concatenate(
                [
                    crops(im, row[:-1], radius)
                    for im, row in zip(images, rs, strict=True)
                ]
            )

        data = collect(train, rows["train"])
        with torch.random.fork_rng(devices=[]):
            net = fit(samples(data, seed), seed, hard)

        def calibration(batch, images, rs):
            labels = inventory.identify(
                np.stack(
                    [
                        appearances(im, row, radius)
                        for im, row in zip(images, rs, strict=True)
                    ]
                )
            )[0]
            scores = np.concatenate(
                [maps(net, b) for b in np.array_split(batch, max(1, len(batch) // 32))]
            )
            return limits(scores, labels.flatten(), len(inventory.expected))

        held = calibration(collect(val, rows["val"]), val, rows["val"])
        full = np.maximum(held, calibration(data, train, rows["train"]))
        return cls(net, inventory, radius, held, full)

    def inspect(self, image, row):
        labels = self.inventory.identify(appearances(image, row, self.radius)[None])[0][
            0
        ]
        scores = maps(self.net, crops(image, row[:-1], self.radius))
        scores[:, ~interior(scores.shape[-1])] = -np.inf
        return labels, scores

    def proposals(self, image, row):
        labels, scores = self.inspect(image, row)
        out = {}
        for rule, cutoffs in [
            ("types", self.held),
            ("pooled", np.full_like(self.held, self.held.max())),
            ("full", self.full),
        ]:
            margin = scores - cutoffs[labels, None, None]
            if margin.max() <= 0:
                continue
            k, y, x = np.unravel_index(margin.argmax(), margin.shape)
            # A 32-pixel training patch slides by four pixels in a 128-pixel view.
            scale = max(2, round(self.radius)) / 64
            pt = np.rint(row[k, :2] + (np.array([x, y]) - 12) * 4 * scale).astype(int)
            disk, refined = segment(image, pt, round(scale * 14))
            mask = scores[k] > 0
            _, blobs = cv.connectedComponents(np.uint8(mask))
            transform = np.float32(
                [
                    [4 * scale, 0, row[k, 0] - 48 * scale],
                    [0, 4 * scale, row[k, 1] - 48 * scale],
                ]
            )
            local = (
                cv.warpAffine(
                    np.float32(blobs == blobs[y, x]), transform, image.shape[1::-1]
                )
                > 0.5
                if mask[y, x]
                else disk
            )
            # Compare a single peak with all positive peaks and those within
            # one training-patch diameter of the strongest local response.
            nearby = np.zeros_like(disk)
            whole = np.zeros_like(disk)
            peaks = mask & (scores[k] == cv.dilate(scores[k], np.ones((5, 5), "uint8")))
            for v, u in zip(*np.where(peaks), strict=True):
                center = np.rint(
                    row[k, :2] + (np.array([u, v]) - 12) * 4 * scale
                ).astype(int)
                part = segment(image, center, max(1, round(14 * scale)))[1]
                whole |= part
                if np.hypot(u - x, v - y) <= 8:
                    nearby |= part
            pad = max(1, round(2 * scale))
            kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (2 * pad + 1,) * 2)
            out[rule] = {
                "whole": whole,
                "nearby": nearby,
                "padded": cv.dilate(np.uint8(nearby), kernel) > 0,
                "single": cv.dilate(np.uint8(refined), kernel) > 0,
                "disk": disk,
                "color": refined,
                "learned": local,
                "union": local | refined,
            }
        return out


@dataclass
class ShadowContext:
    prior: object
    detector: object = None
    model: ComponentShadow | None = None

    @classmethod
    def learn(cls, train, val, seed=42):
        from .component_context import ComponentContext
        from .stroke_surface import StrokeContext

        prior = StrokeContext.learn(train, val, seed)
        stage = prior
        while not isinstance(stage, ComponentContext):
            stage = stage.prior
        scan = stage.logical
        if scan.route != "regions" or scan.inventory is None:
            return cls(prior)
        rows = {
            k: np.stack([np.column_stack(scan.detector.locate(im)) for im in images])
            for k, images in (("train", train), ("val", val))
        }
        inv = scan.inventory
        model = ComponentShadow.learn(inv.net, inv.radius, train, val, rows, seed)
        return cls(prior, scan.detector, model)

    def predict(self, image):
        before = self.prior.predict(image)
        if self.model is None or before.any():
            return before
        row = np.column_stack(self.detector.locate(image))
        result = self.model.proposals(image, row)
        return result.get("types", {}).get("padded", before)
