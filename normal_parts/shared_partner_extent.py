"""Estimate plausible support edits when a link conflicts with both supports."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .linked import basis
from .shared_contact_path import Contact, observe


def fit(colors, heights, seed):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        x = torch.tensor(colors, dtype=torch.float32) / 255
        y = torch.tensor(heights, dtype=torch.float32)
        net = nn.Sequential(
            nn.Linear(3, 24), nn.SiLU(), nn.Linear(24, 24), nn.SiLU(), nn.Linear(24, 1)
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.01)
        for _ in range(400):
            loss = nn.functional.mse_loss(net(x).flatten(), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
        return net.eval()


def spans(height, expected, position, clearance, thick, mode):
    """Consider keeping either edge fixed, preserving the occupied opening."""
    edge = height / 2
    delta = expected - height
    if mode == "centered":
        delta /= 2
    for sign in (-1, 1):
        lo, hi = sorted((edge, edge + delta))
        if mode == "attached":
            lo -= thick
            if delta < 0:
                if edge - sign * position <= clearance + thick:
                    continue
                lo = max(lo, sign * position + clearance)
        if hi > lo:
            yield sign * lo, sign * hi


def outline(view, contact, expected, clearance, shape, mode):
    mask = np.zeros(shape, "B")
    l, r = view.bounds
    mask[:, l:r] = view.material
    model = contact.attachment
    half = model.width / 2
    for j, box in enumerate(view.boxes):
        u, v = basis(box)
        frame = np.stack([u * (1 - 2 * j), v])
        pos = view.positions[j]
        center = box[:2] + pos * v
        cv.fillConvexPoly(mask, np.rint(center + contact.port @ frame).astype("i"), 1)
        for a, b in spans(box[3], expected, pos, clearance, model.thick, mode):
            poly = np.array([[-half, a], [-half, b], [half, b], [half, a]])
            cv.fillConvexPoly(mask, np.rint(box[:2] + poly @ frame).astype("i"), 1)
    return mask > 0


@dataclass
class Review:
    contact: Contact
    net: nn.Module
    colors: np.ndarray
    heights: np.ndarray
    clearance: float
    limits: np.ndarray
    errors: np.ndarray

    @classmethod
    def learn(cls, images, valid, seed):
        contact = Contact.learn(np.stack(images), np.stack(valid), seed)
        if contact is None:
            return None
        model = contact.attachment
        views = [observe(np.rot90(im, model.turn), model) for im in [*images, *valid]]
        n = len(images)
        colors = np.stack([v.color for v in views])
        heights = np.array([v.boxes[:, 3].mean() for v in views])
        clearance = min(np.min(v.boxes[:, 3] / 2 - abs(v.positions)) for v in views)
        net = fit(colors[:n], heights[:n] / model.width, seed)
        review = cls(
            contact, net, colors[:n], heights[:n], clearance, np.zeros(2), np.zeros(3)
        )
        pred = np.stack([review.predict(c) for c in colors])
        errors = abs(pred - heights[:, None])
        review.limits = errors.max(0)
        review.errors = np.r_[
            errors[n:].mean(0), abs(np.median(heights[:n]) - heights[n:]).mean()
        ]
        return review

    @torch.no_grad()
    def predict(self, color):
        nearest = np.argsort(np.linalg.norm(self.colors - color, axis=1))[:5]
        return self.net(
            torch.tensor(color, dtype=torch.float32) / 255
        ).item() * self.contact.attachment.width, np.median(self.heights[nearest])

    def options(self, image, prior):
        out = dict.fromkeys(
            ("centered", "either", "unguarded", "attached", "nearest"), prior
        )
        if not prior.any():
            return out
        model = self.contact.attachment
        v = observe(np.rot90(image, model.turn), model)
        if (
            v is None
            or np.ptp(v.boxes[:, 3]) > self.contact.height
            or v.material.shape[1] < 0.9 * self.contact.span
            or abs(np.median(v.material.sum(0)) - model.thick) > model.thick / 2
        ):
            return out
        rotated = np.rot90(prior, model.turn)
        l, r = v.bounds
        if (rotated[:, l:r] & v.material).sum() <= v.material.sum() / 2:
            return out
        # A link-only warning can indicate damaged insulation. Require at least
        # a strip one link thickness deep on each side before replacing it.
        paired = (
            min(rotated[:, :l].sum(), rotated[:, r:].sum()) >= model.width * model.thick
        )
        expected = self.predict(v.color)
        for method in out:
            if not paired and method != "unguarded":
                continue
            i = int(method == "nearest")
            if abs(expected[i] - v.boxes[:, 3].mean()) > self.limits[i]:
                mask = outline(
                    v,
                    self.contact,
                    expected[i],
                    self.clearance,
                    rotated.shape,
                    "attached" if i or method == "unguarded" else method,
                )
                out[method] = np.rot90(mask, -model.turn)
        return out


@dataclass
class Inspector:
    base: object
    review: Review | None

    @classmethod
    def attach(cls, base, images, valid, seed):
        return cls(base, Review.learn(images[:96], valid, seed))

    def predict(self, image):
        prior = self.base.predict(image)
        return (
            prior
            if self.review is None
            else self.review.options(image, prior)["attached"]
        )
