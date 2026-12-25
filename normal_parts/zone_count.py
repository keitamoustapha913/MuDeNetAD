"""Learn compartment counts from synthetic changes to normal foreground evidence."""

import cv2 as cv
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .landmark_support import field

BINS = 16


def histogram(support, image, select=None):
    """Count pixels in each bin of the learned foreground probability."""
    values = field(support.table, image)
    code = support.zones * BINS + np.minimum(BINS - 1, (values * BINS).astype(int))
    if select is not None:
        code = code[select]
    size = (len(support.typical) + 1) * BINS
    return np.bincount(code.ravel(), minlength=size).reshape(-1, BINS)[1:]


def examples(support, images, seed):
    """Keep the original foreground assignment under simulated exposure changes."""
    rng = np.random.default_rng(seed)
    rows = []
    for image in images:
        foreground = support.observe(image)[0]
        changed = cv.convertScaleAbs(image, alpha=np.exp(rng.uniform(-0.35, 0.35)))
        for view in (image, changed):
            rows.append(
                [histogram(support, view), histogram(support, view, foreground)]
            )
    return np.stack(rows)


def alternatives(normal, parts, donor):
    """Replace like amounts of background when adding or removing a part."""
    background = normal - parts
    area = background.sum(-1, True).clamp_min(1)
    empty = background * normal.sum(-1, True) / area
    remaining = (background * (1 - donor.sum(-1, True) / area)).relu()
    return torch.stack([empty, normal, remaining + parts + donor], 2)


class ZoneCount(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2 * BINS, 32),
            nn.SiLU(),
            nn.Linear(32, 16),
            nn.SiLU(),
            nn.Linear(16, 3),
        )

    def forward(self, counts):
        center = counts.median(1, True).values
        local = counts.sqrt() / 10
        return self.net(torch.cat([local, local - center.sqrt() / 10], -1))

    @classmethod
    def fit(cls, data, seed, *, steps=600):
        normal, parts = torch.tensor(data, dtype=torch.float32).unbind(1)
        n, zones, _ = normal.shape
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            model = cls()
            optimizer = torch.optim.AdamW(model.parameters(), lr=0.006)
            for _ in range(steps):
                ids = torch.randint(n, (32,))
                donor = parts[ids][:, torch.randperm(zones)]
                options = alternatives(normal[ids], parts[ids], donor)
                # Include uniform, sparse and mixed changes. Relative evidence
                # alone cannot tell an entirely doubled set from a normal one.
                prob = torch.rand(len(ids), 3).softmax(-1)
                prob[:8] = torch.eye(3)[torch.randint(3, (8,))]
                prob[8:16] = torch.tensor([0.05, 0.9, 0.05])
                target = torch.multinomial(prob, zones, replacement=True)
                samples = options.gather(
                    2, target[:, :, None, None].expand(-1, -1, 1, BINS)
                ).squeeze(2)
                loss = F.cross_entropy(model(samples).flatten(0, 1), target.flatten())
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        return model.eval()


class ZoneEnsemble:
    def __init__(self, models):
        self.models = models

    @classmethod
    def learn(cls, support, train, seed):
        data = examples(support, train, seed)
        return cls([ZoneCount.fit(data, seed + i) for i in range(3)])

    @torch.no_grad()
    def classify(self, counts):
        x = torch.as_tensor(counts, dtype=torch.float32)
        logits = torch.stack([model(x) for model in self.models])
        return logits.mean(0).argmax(-1).numpy()

    def predict(self, support, image):
        counts = histogram(support, image)
        labels = self.classify(counts[None])[0]
        foreground = field(support.table, image) > support.level
        missing, extra = labels == 0, labels == 2
        mask = np.r_[False, missing][support.zones] | (
            np.r_[False, extra][support.zones] & foreground
        )
        return mask, int(missing.sum()), int(extra.sum())
