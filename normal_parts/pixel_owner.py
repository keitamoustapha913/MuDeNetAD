"""Learn pixel ownership from normal sets with one hidden landmark."""

import cv2 as cv
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from torch import nn

from .set_completion import hide_one


class PixelOwner(nn.Module):
    """Score each role using its usual location and the current set of locations."""

    def __init__(self, centers):
        super().__init__()
        self.register_buffer("centers", centers.detach().clone())
        distances = cdist(centers, centers)
        np.fill_diagonal(distances, np.inf)
        self.spacing = float(np.median(distances.min(1)))
        if not np.isfinite(self.spacing) or self.spacing <= 0:
            raise ValueError("Need distinct landmark positions")
        self.background = False
        self.scorer = nn.Sequential(
            nn.Linear(4, 32), nn.SiLU(), nn.Linear(32, 16), nn.SiLU(), nn.Linear(16, 1)
        )

    def forward(self, query, locations):
        current = (query[:, None] - locations) / self.spacing
        usual = (query[:, None] - self.centers) / self.spacing
        return self.scorer(torch.cat((current, usual), dim=-1)).squeeze(-1)

    @classmethod
    def learn(
        cls, completion, ordered, seed, *, steps=300, background_shape=None, radius=None
    ):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            points = torch.tensor(ordered, dtype=torch.float32)
            model = cls(completion.centers)
            n, k, _ = points.shape
            spread = 0.19 * model.spacing
            if background_shape is not None:
                if radius is None or radius <= 0:
                    raise ValueError(
                        "A positive landmark radius is required for background sampling"
                    )
                model.background = True
                spread = np.hypot(
                    0.4 * radius, float(np.median(completion.scale.numpy()))
                )
                bounds = torch.tensor(background_shape[::-1])
            visible, _ = hide_one(ordered)
            predictions = torch.tensor(
                completion.predict(visible).reshape(ordered.shape)
            )
            opt = torch.optim.AdamW(model.parameters(), lr=0.009)
            idx = torch.arange(128)
            for _ in range(steps):
                sample = torch.randint(n, (128,))
                owner = torch.randint(k, (128,))
                locations = points[sample].clone()
                query = locations[idx, owner] + torch.randn(len(idx), 2) * spread
                # Balance queries near the deleted point with queries near survivors.
                hidden = torch.where(
                    torch.rand(len(idx)) < 0.5, owner, torch.randint(k, (128,))
                )
                locations[idx, hidden] = predictions[sample, hidden]
                if model.background:
                    # Contrast samples near real peaks with independent uniform locations.
                    query[:64] = torch.rand(64, 2) * bounds
                    owner[:64] = k
                logits = model(query, locations)
                if model.background:
                    logits = nn.functional.pad(logits, (0, 1))
                loss = nn.functional.cross_entropy(logits, owner)
                opt.zero_grad()
                loss.backward()
                opt.step()
        return model.eval()

    @torch.no_grad()
    def mask(self, shape, center, visible):
        """Match survivors to the other roles, then evaluate the learned boundary."""
        reference = self.centers.numpy()
        role = np.linalg.norm(reference - center, axis=1).argmin()
        other = np.delete(np.arange(len(reference)), role)
        if len(visible) != len(other):
            raise ValueError("Expected exactly one missing landmark")
        locations = self.centers.clone()
        # Stable tie handling for an unordered input set.
        visible = visible[np.lexsort(visible.T)]
        i, j = linear_sum_assignment(cdist(reference[other], visible))
        locations[other[i]] = torch.tensor(visible[j], dtype=torch.float32)
        locations[role] = torch.as_tensor(center, dtype=torch.float32)
        h, w = shape
        y, x = np.mgrid[:h:4, :w:4]
        queries = torch.tensor(
            np.column_stack([x.ravel(), y.ravel()]), dtype=torch.float32
        )
        logits = self(queries, locations[None])
        rival = logits[:, other].max(1).values
        if self.background:
            rival = rival.clamp_min(0)
        margin = logits[:, role] - rival
        return (
            cv.warpAffine(
                margin.numpy().reshape(x.shape),
                np.float32([[4, 0, 0], [0, 4, 0]]),
                (w, h),
                borderMode=cv.BORDER_REPLICATE,
            )
            > 0
        )
