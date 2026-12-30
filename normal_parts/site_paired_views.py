"""Validate mutual attachment predictability before inspecting two linked regions."""

from dataclasses import dataclass

import numpy as np

from . import site_attachment_offsets as attachment
from . import site_gray_path as gray
from . import site_pair_damage as damage
from . import site_support as support
from .data import load_normals, read
from .site_aligned_support import AlignedSupport
from .site_border_link import BorderLink, reach
from .site_expansion import Expansion
from .site_link_edit import SupportPrediction
from .site_span_path import SpanPath

POLICIES = ("inventory", "relative_size", "surface", "intensity", "complete")


def predictable(offsets, n, seed):
    """Both directions must halve validation error over constant predictors."""
    for x in (offsets, offsets[:, ::-1].copy()):
        baseline = abs(x[n:, 1] - np.median(x[:n, 1])).mean()
        error = abs(attachment.errors(x, n, seed)[n:]).mean()
        if not error < 0.5 * baseline:
            return False
    return True


def qualifies(train, val, ref, seed):
    bounds = attachment.gap(ref)
    if (
        bounds is None
        or bounds[1] <= 0
        or bounds[2] >= train.shape[2 - bounds[0]]
        or bounds[2] - bounds[1] < 12
        or len(train) < 8
        or not len(val)
    ):
        return False
    _, sizes, rows = attachment.measure(np.concatenate([train, val]), ref, len(train))
    return sizes.min() > 0 and predictable(rows[:, :, 0], len(train), seed)


@dataclass
class Intensity:
    net: object
    span: float
    area: float

    @classmethod
    def learn(cls, bridge, train, val, seed):
        data = gray.samples(bridge, train, seed)
        if data is None:
            return None
        net = gray.fit(data, seed)
        spans, areas = [], []
        for image in val:
            obs = gray.components(bridge, image, net)
            if obs is not None:
                spans.append(obs[0])
                areas.append(obs[2].sum())
        if len(spans) < 0.8 * len(val) or not spans:
            return None
        return cls(
            net, float(np.quantile(spans, 0.05)), max(bridge.width**2, max(areas))
        )

    def revise(self, bridge, image, missing, prior):
        obs = gray.components(bridge, image, self.net)
        if obs is None or obs[0] < self.span:
            return prior
        if obs[2].sum() > self.area:
            return obs[2]
        return obs[1] if missing else prior


@dataclass
class Surface:
    found: tuple
    model: damage.PairedDamage
    depth: float
    maximum: float

    @classmethod
    def learn(cls, train, val, seed):
        found = support.discover(train, seed)
        if found is None:
            return None
        a, b = ([support.views(im, found) for im in images] for images in (train, val))
        model = damage.PairedDamage.learn(a, b, seed, partner=False)
        if model is None:
            return None
        model.limit = max(0.9, model.limit)
        depth = np.median([v[1][1] for pair in a for v in pair])
        return cls(found, model, depth, max(support.thickness(im, found) for im in val))

    def predict(self, image):
        if support.thickness(image, self.found) > self.maximum:
            return None
        return self.model.predict(
            support.views(image, self.found), image.shape[:2], self.found[1], self.depth
        )


@dataclass
class Views:
    link: BorderLink
    sizes: SupportPrediction
    path: SpanPath | None
    surface: Surface | None
    intensity: Intensity | None
    expansion: Expansion | None
    aligned: AlignedSupport | None

    @classmethod
    def learn(cls, train, val, seed):
        link = BorderLink.learn(train, val, seed)
        if link is None:
            return None
        bridge = link.bridge
        sizes = SupportPrediction.learn(bridge, train, val, seed)
        if sizes is None:
            return None
        return cls(
            link,
            sizes,
            SpanPath.learn(bridge, train, val, seed, "both"),
            Surface.learn(train, val, seed),
            Intensity.learn(bridge, train, val, seed),
            Expansion.learn(bridge, train),
            AlignedSupport.learn(bridge, train, val, seed),
        )

    def predict(self, image):
        bridge = self.link.bridge
        blank = np.zeros(image.shape[:2], bool)
        options = bridge.options(image, support_model=self.sizes)
        initial = (
            ~blank
            if (reach(bridge, image) < self.link.minimum).all()
            else next(iter(options.values()), blank)
        )
        local = self.path.predict(bridge, image, initial) if self.path else initial
        if self.surface:
            mask = self.surface.predict(image)
            if mask is not None and mask.any():
                local = mask
        corrected = (
            self.intensity.revise(bridge, image, "missing" in options, local)
            if self.intensity
            else local
        )
        final = corrected
        if self.expansion:
            mask = self.expansion.predict(bridge, image, blank)
            if mask.any():
                final = mask
        mask = damage.third(bridge, image)
        if mask is not None and mask.any():
            final = mask
        if self.aligned and not final.any():
            final = self.aligned.predict(bridge, image, blank)
        return initial, local, corrected, final


def inspect(root, paths, train, val, ref, seed):
    if not qualifies(train, val, ref, seed):
        return None
    model = Views.learn(
        load_normals(root / "train/good"), load_normals(root / "validation/good"), seed
    )
    if model is None:
        return None
    return (model.predict(read(path)) for path in paths)
