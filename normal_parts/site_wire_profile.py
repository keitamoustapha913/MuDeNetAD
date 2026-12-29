"""Refine small span warnings in coordinates that follow the material."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .bridge import ends
from .linked import sample_strip
from .site_span_attachment import Attachment
from .site_span_detail import trace


def fragments(image, bridge):
    """A cut can split the foreground into pieces shorter than half the span."""
    boxes = ends(image, bridge.cut, bridge.response)
    if len(boxes) != 2:
        return None
    left = boxes[0][0] + boxes[0][2]
    right = boxes[1][0]
    if right - left < 0.75 * bridge.gap:
        return None
    roi = image[:, left:right]
    bw = cv.morphologyEx(
        (bridge.response(roi) > bridge.cut / 2).astype("B"),
        cv.MORPH_OPEN,
        np.ones((3, 3), "B"),
    )
    _, labels, stats, _ = cv.connectedComponentsWithStats(bw)
    mask = np.isin(labels, np.where(stats[1:, 2] > bridge.pitch)[0] + 1)
    if not mask.any() or mask.sum() < 0.5 * bridge.width * (right - left):
        return None
    color = np.median(roi[mask], 0)
    result = sample_strip(roi, mask, color, max(2, round(bridge.width * 0.4)))
    if result is None:
        return None
    path, obs = result
    return left, path, obs * 255


def strip(image, section, allow_fragments):
    bridge = section.bridge
    link = Attachment.locate(image, bridge)
    row = trace(image, bridge, link) if link is not None else None
    if row is None and allow_fragments:
        row = fragments(image, bridge)
    if row is None:
        return None
    left, path, obs = row
    pad = max(1, round(bridge.width))
    yy = np.rint(path).astype(int)[:, None] + np.arange(-pad, pad + 1)
    if yy.min() < 0 or yy.max() >= len(image):
        return None
    xx = left + np.arange(len(path))[:, None]
    return image[yy, xx], yy, xx, section.group(obs)


def distribution(items):
    samples = np.concatenate([v[20:-20:3] for v in items]).astype("f")
    center = np.median(samples, axis=0)
    delta = samples - center
    cov = np.einsum("nwi,nwj->wij", delta, delta) / len(delta) + np.eye(3) * 10
    return center, np.linalg.inv(cov)


def train_net(groups, models, seed):
    rng = np.random.default_rng(seed)
    samples, med = [], []
    for label, items in groups.items():
        for im in items:
            for _ in range(5):
                j = rng.integers(16, len(im) - 48)
                samples.append(im[j : j + 32])
                med.append(models[label][0])
    a = torch.tensor(np.stack(samples), dtype=torch.float32) / 255
    b = torch.tensor(np.stack(med), dtype=torch.float32)[:, None] / 255
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = nn.Sequential(
            nn.Conv2d(6, 16, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(16, 12, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(12, 1, 1),
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.004)
        y, x = torch.meshgrid(torch.arange(32), torch.arange(a.shape[2]), indexing="ij")
        for _ in range(500):
            ids = torch.randint(len(a), (24,))
            z = a[ids]
            u, v, r, t, h, alpha = torch.rand(6, len(ids), 1, 1)
            dx = x - (x.max() * (0.2 + 0.6 * u))
            dy = y - (6 + 20 * v) + dx * (h - 0.5) * 3
            mask = (dx / (1 + r * 6)) ** 2 + (dy / (1 + t * 10)) ** 2 < 1
            color = torch.rand(len(ids), 1, 1, 3)
            mod = z + mask[:, :, :, None] * (0.35 + 0.65 * alpha[:, :, :, None]) * (
                color - z
            )
            feats = torch.cat([mod, mod - b[ids]], -1)
            logit = net(feats.permute(0, 3, 1, 2))[:, 0]
            loss = nn.functional.binary_cross_entropy_with_logits(
                logit, mask.float(), pos_weight=torch.tensor(3.0)
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net.eval()


def select(distance, logits, mode):
    if mode == "direct":
        return distance > 5
    if mode == "neural":
        return logits > 0
    return (distance > 5) | ((distance > 3) & (logits > 0))


def replace(previous, candidate):
    # Reconsider a smaller mask only when the old outline points elsewhere.
    area = previous.sum()
    return candidate.sum() > area or (
        candidate.sum() >= 0.65 * area and (candidate & previous).sum() <= 0.25 * area
    )


@dataclass
class WireProfile:
    section: object
    models: dict
    net: nn.Module | None
    mode: str

    @classmethod
    def learn(cls, section, train, seed, mode):
        if mode not in ("direct", "neural", "fused"):
            raise ValueError("Unknown wire profile method")
        groups = {}
        for image in train:
            row = strip(section.bridge.orient(image), section, False)
            if row is not None and len(row[0]) > 80:
                groups.setdefault(row[3], []).append(row[0])
        if not groups:
            return None
        models = {label: distribution(items) for label, items in groups.items()}
        net = None if mode == "direct" else train_net(groups, models, seed)
        return cls(section, models, net, mode)

    @torch.no_grad()
    def predict(self, image, prior):
        bridge = self.section.bridge
        radius = max(1, round(bridge.width))
        if not prior.any() or prior.sum() > (3 * radius) ** 2:
            return prior
        row = strip(bridge.orient(image), self.section, True)
        if row is None or row[3] not in self.models:
            return prior
        obs, y, x, label = row
        oriented = prior.T if bridge.axis else prior
        old = oriented[y, x]
        if old.sum() < 0.8 * prior.sum():
            return prior
        j = np.where(old)[0]
        margin = round(1.8 * radius)
        if j.min() < margin or j.max() >= len(obs) - margin:
            return prior
        center, inv = self.models[label]
        delta = obs - center
        d = np.sqrt(np.einsum("nwi,wij,nwj->nw", delta, inv, delta))
        logits = None
        if self.net is not None:
            a = obs.astype("f") / 255
            z = torch.from_numpy(np.concatenate([a, a - center / 255], -1))
            logits = self.net(z.permute(2, 0, 1)[None])[0, 0].numpy()
        candidate = select(d, logits, self.mode)
        candidate[: max(0, j.min() - 3 * radius)] = False
        candidate[j.max() + 3 * radius + 1 :] = False
        if not replace(old, candidate):
            return prior
        out = np.zeros_like(oriented)
        out[y, x] = candidate
        return out.T if bridge.axis else out
