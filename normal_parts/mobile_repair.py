"""Add learned outline and color checks to the logical scan for mobile scenes."""

from dataclasses import dataclass

import numpy as np

from .color_corruption import ColorCorruption
from .logical_scan import LogicalScan
from .outline_completion import OutlineCompletion


@dataclass
class MobileRepair:
    scan: LogicalScan
    outline: OutlineCompletion | None
    color: ColorCorruption | None

    @classmethod
    def learn(cls, train, val, seed=42, *, rows=None):
        scan = LogicalScan.learn(train, val, seed, rows=rows)
        if scan.route != "mobile":
            return cls(scan, None, None)
        return cls(
            scan,
            OutlineCompletion.learn(train, val, seed),
            ColorCorruption.learn(train, val, seed),
        )

    def masks(self, image, *, row=None):
        base = self.scan.predict(image, row=row)
        gap = (
            self.outline.masks(image)["guarded"]
            if self.outline
            else np.zeros_like(base)
        )
        color = self.color.predict(image) if self.color else np.zeros_like(base)
        return {
            "base": base,
            "guarded": base | gap,
            "color": base | color,
            "both": base | gap | color,
        }

    def predict(self, image, *, row=None):
        return self.masks(image, row=row)["both"]
