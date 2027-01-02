"""Recognize incompatible paired supports directly from healthy color examples."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from .shared_partner_extent import Review as Extent
from .shared_partner_extent import observe, outline


class Memory(nn.Module):
    """Learn channel bandwidths by predicting each example from the others."""

    def __init__(self, colors, heights):
        super().__init__()
        x = torch.tensor(colors, dtype=torch.float64)
        self.register_buffer("colors", x)
        self.register_buffer("heights", torch.tensor(heights, dtype=x.dtype))
        self.log_width = nn.Parameter(x.std(0).clamp_min(1).log())

    def forward(self, x, exclude_self=False):
        delta = (x[:, None] - self.colors) / self.log_width.exp()
        distances = delta.square().sum(-1)
        if exclude_self:
            distances = distances.masked_fill(
                torch.eye(len(x), dtype=torch.bool), torch.inf
            )
        weights = (-distances / 2).softmax(-1)
        return weights @ self.heights, (weights @ self.colors - x).norm(dim=1)

    @classmethod
    def learn(cls, colors, heights):
        net = cls(colors, heights)
        opt = torch.optim.Adam(net.parameters(), lr=0.04)
        for _ in range(250):
            pred, _ = net(net.colors, True)
            loss = (pred - net.heights).square().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        return net.eval().requires_grad_(False)


@dataclass
class Review:
    extent: Extent
    memory: Memory
    tolerance: float
    novelty: float
    validation_error: float
    mean_limit: float = 0.0

    @classmethod
    def learn(cls, images, valid, seed):
        extent = Extent.learn(images, valid, seed)
        if extent is None:
            return None
        net = Memory.learn(extent.colors, extent.heights)
        model = extent.contact.attachment
        views = [observe(np.rot90(im, model.turn), model) for im in [*images, *valid]]
        pairs = torch.tensor(np.stack([v.boxes[:, 3] for v in views]))
        views = views[len(images) :]
        colors = torch.tensor(
            np.stack([v.color for v in views]), dtype=net.colors.dtype
        )
        heights = torch.tensor([v.boxes[:, 3].mean() for v in views])
        train, train_error = net(net.colors, True)
        pred, error = net(colors)
        deviation = (pred - heights).abs()
        return cls(
            extent,
            net,
            (torch.cat([train, pred])[:, None] - pairs).abs().max().item(),
            max(train_error.max().item(), error.max().item()),
            deviation.mean().item(),
            max((train - net.heights).abs().max().item(), deviation.max().item()),
        )

    def candidate(self, image, check_color=True, mode="independent"):
        """Decide without access to any earlier warning mask."""
        contact = self.extent.contact
        turn = contact.attachment.turn
        rotated = np.rot90(image, turn)
        view = observe(rotated, contact.attachment)
        if view is None or np.ptp(view.boxes[:, 3]) > contact.height:
            return None
        pred, error = self.memory(
            torch.tensor(view.color[None], dtype=self.memory.colors.dtype)
        )
        if check_color and error.item() > self.novelty:
            return None
        delta = pred.item() - view.boxes[:, 3]
        if mode == "average":
            if abs(delta.mean()) <= self.mean_limit:
                return None
        elif not (np.all(delta > self.tolerance) or np.all(delta < -self.tolerance)):
            return None
        height = pred.item()
        if mode == "independent":
            height = self.extent.predict(view.color)[0]
        mask = outline(
            view,
            contact,
            height,
            self.extent.clearance,
            rotated.shape[:2],
            "attached",
        )
        return np.rot90(mask, -turn)

    def options(self, image, prior):
        out = {"prior": self.extent.options(image, prior)["attached"]}
        for name in ("unchecked", "average", "memory", "independent"):
            candidate = self.candidate(image, name != "unchecked", name)
            out[name] = prior if candidate is None else candidate
        return out


@dataclass
class Inspector:
    """Replace the partner extent step after material refinement."""

    base: object
    review: Review | None

    @classmethod
    def attach(cls, base, images, valid, seed):
        return cls(base, Review.learn(images[:96], valid, seed))

    def predict(self, image):
        if self.review is not None:
            candidate = self.review.candidate(image)
            if candidate is not None:
                return candidate
        return self.base.predict(image)
