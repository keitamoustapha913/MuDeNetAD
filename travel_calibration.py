"""Cross-fit normal-only calibration for unseen edge distances."""

from dataclasses import dataclass

import numpy as np
import torch

from travel_forecast import Forecast, clearances, episodes, fit, gaps
from travel_support import samples


@torch.no_grad()
def predict(source, nearest, seed):
    model, scale = fit(source, seed)
    x = torch.from_numpy(gaps(nearest))
    return (model(torch.log1p(x / scale)) * scale).numpy()[:, 1]


def estimate(values, seed):
    predictions = []
    for i, side in enumerate(values):
        source = np.delete(values, i, axis=0)
        residuals = []
        for j, cal in enumerate(source):
            nearest, y = episodes(cal[None], np.random.default_rng(seed), 1024)
            residuals.extend(y - predict(np.delete(source, j, axis=0), nearest, seed))
        _, extra = episodes(source, np.random.default_rng(seed), 4096)
        control = float(np.quantile(extra, 0.95))
        predicted = float(predict(source, np.sort(side)[None, :8], seed)[0])
        delta = float(np.quantile(residuals, 0.95))
        predictions.append([predicted, control, max(0, predicted + delta)])
    return np.array(predictions)


@dataclass
class Calibrated(Forecast):
    @classmethod
    def learn(cls, rows, seed):
        pos, _ = samples(rows, 42)
        values = clearances(pos)
        return cls(values.min(1), estimate(values, seed))

    def limits(self):
        return {
            name: np.where(self.observed <= self.extra[:, i], 0, self.observed)
            for i, name in enumerate(("network", "constant", "adjusted"))
        }
