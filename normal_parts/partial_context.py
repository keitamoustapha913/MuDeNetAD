"""Recheck a single predictive landmark using an independently selected crop."""

from dataclasses import dataclass

import numpy as np
from scipy.spatial.distance import cdist

from .code_pixels import Support
from .conflict_pixels import ConflictPixels, fit_pixels, ordered, templates
from .context_boundary import ContextBoundary
from .context_views import collect, features, observe
from .discovery import feature_modes
from .inner_pattern import InnerPattern
from .role_exchange import RoleExchange
from .view_scale import StableView, crop


def normalized(values, size):
    patches = crop(values, size)
    return patches / np.maximum(np.linalg.norm(patches, axis=1, keepdims=True), 1e-6)


@dataclass
class PartialContext:
    field: ConflictPixels
    role: int
    context: Support
    patch: Support
    icon: np.ndarray
    pattern: InnerPattern | None = None
    boundary: ContextBoundary | None = None
    exchange: RoleExchange | None = None

    @classmethod
    def learn(cls, code, train, val, rows, seed):
        if len(code.networks) != 1 or len(code.centers) <= 1:
            return None
        role = next(iter(code.networks))
        centers, r = code.centers, code.radius
        points = rows["train"][:, :-1, :2]
        p, z = collect(train, points, centers, r)
        v, a = collect(val, rows["val"][:, :-1, :2], centers, r)
        labels = feature_modes(z, seed)
        modes = np.stack([z[labels == j].mean(0) for j in np.unique(labels)])
        expected = cdist(a, modes).argmin(1)
        if len(modes) < 2 or len(np.unique(expected)) != len(modes):
            return None
        x = features(p)[:, role]
        u = features(v)[:, role]
        net = StableView.fit(x, labels, u, expected, seed)
        if net is None:
            return None
        field = ConflictPixels(
            centers,
            r,
            modes,
            {role: net},
            fit_pixels(train, labels, seed),
            templates(train, points, labels, centers, r),
        )
        # Calibrate with the least typical held-out or leave-one-out example.
        ref = normalized(x, net.size)
        patch = Support.learn(ref, normalized(u, net.size))
        distances = cdist(ref, ref)
        np.fill_diagonal(distances, np.inf)
        patch.limit = max(patch.limit, float(distances.min(1).max()))
        common, change = field.masks[role]
        icon = common & change
        model = cls(field, role, Support.learn(z, a), patch, icon)
        model.pattern = InnerPattern.learn(model, train, val, rows)
        if model.pattern:
            model.boundary = ContextBoundary.learn(model, train, val, rows)
        model.exchange = RoleExchange.learn(model, train, val, rows, seed)
        return model

    def proposals(self, image, row):
        output = self.conflicts(image, row)
        if self.pattern:
            output.update(self.pattern.proposals(self, image, row, output))
            if self.boundary:
                output.update(self.boundary.proposals(self, self.pattern, image, row))
        if self.exchange:
            alternatives = self.exchange.proposals(self, image, row)
            output.update(alternatives)
            if (
                "roles" in alternatives
                and "band" not in output
                and (
                    "shift" not in alternatives
                    or self.exchange.familiar(self, image, row)
                )
            ):
                output["registered"] = alternatives["roles"]
        return output

    def conflicts(self, image, row):
        r = self.field.radius
        h, w = image.shape[:2]
        points = ordered(self.field.centers, row[:-1, :2])
        if (points < r).any() or (points > [w - r, h - r]).any():
            return {}
        p, z = observe(image, points, r)
        view = self.field.links[self.role]
        x = features(p[None])[:, self.role]
        if view.classify(x)[0] == cdist(z[None], self.field.modes).argmin():
            return {}
        mask = self.field.predict(image, row[:-1, :2], np.ones((h, w), bool))
        if mask is None:
            return {}
        patch_ok = self.patch.accepts(normalized(x, view.size)[0])
        context_ok = self.context.accepts(z)
        out = {}
        if patch_ok and context_ok:
            out["surroundings"] = mask.copy()
        cx, cy = points[self.role]
        mask[cy - r : cy + r, cx - r : cx + r] |= self.icon
        out["unfiltered"] = mask
        if patch_ok:
            out["patch"] = mask
        if context_ok:
            out["context"] = mask
        if patch_ok and context_ok:
            out["paired"] = mask
        return out

    def predict(self, image, row, prior):
        options = self.proposals(image, row)
        return next(
            (
                options[k]
                for k in ("registered", "band", "visible", "paired")
                if k in options
            ),
            prior,
        )
