"""Combine registered parts with texture observations between learned landmarks."""

from dataclasses import dataclass

import numpy as np

from .path_surface import PathSurface
from .surface_scan import SurfaceScan


@dataclass
class PathScan:
    prior: SurfaceScan
    surface: PathSurface | None

    @property
    def scan(self):
        return self.prior.scan

    @classmethod
    def learn(cls, train, val, seed=42):
        prior = SurfaceScan.learn(train, val, seed)
        scan = prior.scan
        if prior.surface is None or scan.base.paths is None:
            return cls(prior, None)
        paths = scan.base.paths
        rows = {
            name: np.stack([np.column_stack(scan.detector.locate(im)) for im in images])
            for name, images in (("train", train), ("val", val))
        }
        return cls(prior, PathSurface.learn(paths.texture, paths.gap, train, val, rows))

    def masks(self, image):
        prior = self.prior.predict(image)
        if self.surface is None:
            return {"prior": prior, "guarded": prior, "continuous": prior}
        scan = self.prior.scan
        row = np.column_stack(scan.detector.locate(image))
        out = self.surface.masks(image, row, prior)
        candidate = out["relaxed"]
        out["supported"] = out["guarded"] = out["continuous"] = prior
        if candidate is prior or not self.surface.supported(row):
            return out
        out["supported"] = candidate
        # A uniformly novel strip can explain a spurious alarm at an attachment.
        if out["whole"] is candidate:
            out["continuous"] = candidate
        if prior.any():
            # Preserve compact existing localizations and explicit link corrections.
            if prior.sum() <= self.surface.gap.width * np.linalg.norm(
                row[0, :2] - row[1, :2]
            ):
                return out
            masks = scan.base.masks(image, row)
            if not np.array_equal(masks["confirmed"], masks["routed"]):
                return out
        out["guarded"] = out["continuous"] = candidate
        return out

    def predict(self, image):
        return self.masks(image)["continuous"]
