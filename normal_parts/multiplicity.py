"""Learn a stable object count from repeated sets of proposal strengths."""

import numpy as np
import torch
from scipy.stats import hypergeom
from torch import nn
from torch.nn import functional as F


class MultiplicityNet(nn.Module):
    """Classify a proposal without seeing its rank or the product category."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(1, 16), nn.Tanh(), nn.Linear(16, 1))

    def forward(self, strengths):
        return self.net(strengths[..., None]).squeeze(-1)

    @staticmethod
    def objective(values, logits):
        p = logits.sigmoid()
        # The two soft groups should reconstruct the measured strengths.
        # Compact groups alone could split a diverse family of genuine parts.
        error = 0
        for weight in (p, 1 - p):
            center = (weight * values).sum() / weight.sum().clamp_min(1e-6)
            error = error + (weight * (values - center).square()).mean()
        error = error / values.var().clamp_min(1e-6)
        # Encourage repeatable counts, decisive assignments and use of
        # both groups. Only the strongest and weakest provide orientation.
        consistency = p.sum(1).var() / values.shape[1]
        confidence = (p * (1 - p)).mean()
        high = logits.gather(1, values.argmax(1, keepdim=True))
        low = logits.gather(1, values.argmin(1, keepdim=True))
        ends = F.softplus(-high).mean() + F.softplus(low).mean()
        return error + consistency + confidence + ends

    @staticmethod
    def normalize(scores, scale):
        # A bright reflection can be much stronger than every other response.
        # Map nonnegative scores to [0, 2) and preserve ordering.
        scores = np.asarray(scores, dtype=np.float64)
        return 2 * scores / (scores + scale)

    @classmethod
    def learn(cls, scores, seed):
        scores = np.asarray(scores, dtype=np.float64)
        if scores.ndim != 2 or len(scores) < 6 or scores.shape[1] < 2:
            return None
        if not np.isfinite(scores).all() or scores.min() < 0:
            raise ValueError("Expected finite nonnegative proposal strengths")
        rng = np.random.default_rng(seed)
        fit, hold = np.split(rng.permutation(len(scores)), [len(scores) * 2 // 3])
        train = scores[fit]
        if np.ptp(train) == 0:
            return None
        scale = np.exp(np.mean(np.log(train[train > 0])))
        x = torch.tensor(cls.normalize(scores, scale), dtype=torch.float32)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            model = cls()
            optimizer = torch.optim.AdamW(model.parameters(), lr=0.025)
            for _ in range(250):
                batch = x[rng.choice(fit, size=64)]
                # Perturb the overall response strength together within each view.
                noisy = batch * torch.exp(torch.randn(len(batch), 1) * 0.07)
                loss = cls.objective(batch, model(noisy))
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        model.eval()
        model.scale = float(scale)
        with torch.no_grad():
            chosen = (model(x) > 0).numpy()
        counts = chosen.sum(1)
        count = int(np.bincount(counts[fit]).argmax())
        if count == 0 or count == scores.shape[1]:
            return None
        # Permuting proposals across held-out photos preserves every score
        # but destroys stable inventories. Reject unsupported groupings.
        actual = chosen[hold]
        agreement = int((counts[hold] == count).sum())
        # Exact chance of recovering this count in one random regrouping,
        # without resampling noise on small validation sets.
        chance = hypergeom.pmf(count, actual.size, actual.sum(), actual.shape[1])
        if agreement <= len(hold) * max(chance, 0.5):
            return None
        model.count = count
        model.agreement = agreement
        model.chance = float(chance)
        model.holdout = len(hold)
        return model

    @torch.no_grad()
    def classify(self, scores):
        x = torch.tensor(self.normalize(scores, self.scale), dtype=torch.float32)
        return (self(x) > 0).numpy()
