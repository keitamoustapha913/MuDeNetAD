"""Learn shared motion layers from a collection of unlabelled normal views."""

import cv2 as cv
import numpy as np
import torch
from torch import nn


class MotionSlots(nn.Module):
    """A denoising bottleneck assigns each site to a convex mixture of trajectories."""

    def __init__(self, width, slots=8):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(width, 64), nn.SiLU(), nn.Linear(64, slots)
        )
        self.trajectories = nn.Parameter(torch.randn(slots, width) * 0.02)

    def forward(self, x):
        weights = torch.softmax(self.encoder(x), dim=-1)
        return weights, weights @ self.trajectories


def discover(flow, seed=42):
    torch.manual_seed(seed)
    n, h, w, _ = flow.shape
    x = torch.from_numpy(flow).clamp(-20, 20)
    x = x - x.mean(0)
    x = x.permute(1, 2, 0, 3).reshape(h * w, 2 * n)
    x = x / (x.square().mean(1, keepdim=True) + 4).sqrt()
    model = MotionSlots(2 * n)
    opt = torch.optim.AdamW(model.parameters(), lr=0.025)
    for step in range(500):
        batch = x[torch.randint(len(x), (1024,))]
        corrupted = nn.functional.dropout(batch, p=0.25)
        weights, recon = model(corrupted)
        loss = (batch - recon).square().mean() + 0.005 * (
            1 - weights.square().sum(-1)
        ).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        masks = model(x)[0].view(h, w, -1).numpy()
    return masks, model


def histogram(im):
    return cv.calcHist([im], [0, 1, 2], None, [4] * 3, [0, 256] * 3).flatten() ** 0.5


def appearance_modes(images, seed=42):
    """Select the cluster count by histogram silhouette, including a one-mode fallback."""
    return feature_modes(np.stack([histogram(im) for im in images]), seed)


def feature_modes(features, seed):
    """Select appearance modes from a whole image or a local descriptor."""
    from scipy.cluster.vq import kmeans2
    from scipy.spatial.distance import cdist

    dist = cdist(features, features)
    best = 0.4
    labels = np.zeros(len(features), dtype=int)
    for k in range(2, min(9, 1 + len(features) // 8)):
        _, l = kmeans2(features, k, minit="++", seed=seed, iter=30)
        sizes = np.bincount(l, minlength=k)
        if sizes.min() < 8:
            continue
        means = np.stack([dist[:, l == j].mean(1) for j in range(k)]).T
        a = means[np.arange(len(l)), l] * sizes[l] / (sizes[l] - 1)
        means[np.arange(len(l)), l] = np.inf
        b = means.min(1)
        quality = np.mean((b - a) / np.maximum(np.maximum(a, b), 1e-8))
        if quality > best:
            best = quality
            labels = l
    return labels


def track(images, labels):
    """Collect within-mode optical flow so appearance changes do not mimic motion."""
    h, w = images.shape[1:3]
    p = np.stack(np.meshgrid(np.arange(2, w, 4), np.arange(2, h, 4)), -1).astype("f")
    flows = []
    for mode in np.unique(labels):
        members = images[labels == mode]
        a = np.array(
            [
                cv.resize(im, (10, 20), interpolation=cv.INTER_AREA).flatten()
                for im in members
            ],
            dtype="f",
        )
        ii = np.argmin(np.linalg.norm(a - a.mean(0), axis=1))
        ref = cv.cvtColor(members[ii], cv.COLOR_BGR2GRAY)
        for im in members[:: max(1, len(members) // 32)]:
            cur = cv.cvtColor(im, cv.COLOR_BGR2GRAY)
            pts, st, _ = cv.calcOpticalFlowPyrLK(
                ref, cur, p.reshape(-1, 2), None, winSize=(19, 19), maxLevel=2
            )
            f = pts.reshape(p.shape) - p
            f[
                (np.max(abs(f), axis=2) > min(h, w) / 8)
                | (st.reshape(p.shape[:2]) == 0)
            ] = 0
            flows.append(f)
    return np.array(flows)


def regions(masks, flow):
    """Keep contiguous slots whose coherent displacement exceeds tracking noise."""
    result = []
    for m in masks.transpose(2, 0, 1):
        hard = np.uint8(cv.GaussianBlur(m, (5, 5), 1) > 0.5)
        _, label, stats, _ = cv.connectedComponentsWithStats(hard)
        for i, (x, y, w, h, area) in enumerate(stats[1:], 1):
            if area < 0.01 * hard.size or area > 0.4 * hard.size or area < 0.5 * w * h:
                continue
            local = flow[:, label == i]
            trajectory = np.median(local, axis=1)
            spread = trajectory.std(0)
            noise = np.median(np.linalg.norm(local - trajectory[:, None], axis=-1))
            if spread.max() < max(2 * noise, 0.015 * min(hard.shape) * 4):
                continue
            result.append(tuple(int(v * 4) for v in (x, y, w, h)))
    return sorted(result)
