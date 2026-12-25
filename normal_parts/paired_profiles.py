"""Learn complementary appearances around pairs of freely moving landmarks."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np

from .compatibility import Compatibility
from .nested import CountNet


def aligned_views(image, points, radius):
    """Orient each view toward sustained bright texture at the landmark scale."""
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY).astype("f")
    angle = np.arange(360) * np.pi / 180
    axes = np.stack([np.cos(angle), np.sin(angle)], 1).astype("f")
    origins = points[:, None, None, :2]
    distance = np.linspace(radius, 10 * radius, 96)
    rays = origins + axes[None, :, None] * distance[None, None, :, None]

    def sample(plane, grid):
        coords = grid.reshape(-1, grid.shape[-2], 2).astype("f")
        return cv.remap(plane, coords, None, cv.INTER_LINEAR).reshape(grid.shape[:-1])

    texture = cv.blur(abs(gray - cv.blur(gray, (5, 5))), (5, 5))
    response = sample(gray, rays) + 4 * sample(texture, rays)
    weights = np.linspace(1, 0.15, len(distance))
    best = (response.clip(0, 255) * weights).mean(-1).argmax(1)
    along = axes[best, None, None]
    across = along[..., ::-1] * [1, -1]
    y, x = np.mgrid[-24:25, -10:201:2]
    grid = origins + (along * x[..., None] + across * y[..., None]) * (radius / 20)
    return sample(gray, grid).astype("uint8"), grid


def profiles(views):
    # Equal bins along each ray. Pool over the central band for pose tolerance.
    band = views[..., 17:32, 6:].astype("f")
    return band.reshape(*band.shape[:-2], 15, 20, 5).mean((-3, -1))


def contrast_box(views, kinds, valid):
    """Locate the stable visual difference between the two discovered classes."""
    medians = [np.median(views[valid][kinds[valid] == k], 0) for k in range(2)]
    diff = abs(medians[0] - medians[1])
    if not diff.max():
        return None
    return cv.boundingRect(np.uint8(cv.blur(diff, (5, 5)) > diff.max() * 0.2))


@dataclass
class PairedProfiles:
    inventory: object
    classifier: CountNet
    box: tuple
    agreement: float
    shuffled: float
    relation: Compatibility
    extent: object = None
    correct_axis: bool = True
    accept_normal: bool = True

    @classmethod
    def learn(cls, inventory, train, validation, seed):
        if inventory.fixed or inventory.model.count != 2:
            return None

        def collect(images):
            return np.stack(
                [
                    aligned_views(
                        im, inventory.model.locate(im)[0][:2], inventory.radius
                    )[0]
                    for im in images
                ]
            )

        views = collect(train)
        codes = profiles(views)
        classifier = CountNet.discover(codes, seed)
        if classifier is None:
            return None
        kinds, confidence = classifier.identify(codes)
        relation = Compatibility.learn(kinds, seed, exchangeable=True)
        if relation is None:
            return None
        valid = relation.accepts(kinds) & (confidence > classifier.limit)
        if valid.mean() < 0.75:
            return None
        box = contrast_box(views, kinds, valid)
        if not box or not box[2] or not box[3]:
            return None
        held, _ = classifier.identify(profiles(collect(validation)))
        agreement = float(relation.accepts(held).mean())
        # Exact expected agreement under uniform re-pairing of pooled instances.
        pairs = np.stack(np.meshgrid(held.ravel(), held.ravel()), axis=-1)
        shuffled = float(relation.accepts(pairs).mean())
        if agreement < 0.9 or agreement - shuffled < 0.3:
            return None
        return cls(inventory, classifier, box, agreement, shuffled, relation)

    def predict(self, image):
        points, scores = self.inventory.model.locate(image)
        if self.extent is not None and scores[1] >= self.inventory.threshold:
            repair = self.extent.predict(
                image,
                points,
                self.inventory.radius,
                correct=self.correct_axis,
                accept_normal=self.accept_normal,
            )
            if repair is not None:
                return repair if repair.any() else None
        if not (scores[1] >= self.inventory.threshold > scores[2]):
            return None
        views, grid = aligned_views(image, points[:2], self.inventory.radius)
        kinds, confidence = self.classifier.identify(profiles(views))
        if self.relation.accepts(kinds) or confidence < self.classifier.limit:
            return None
        # Both corrections are plausible when the pair contains two of one type.
        x, y, w, h = self.box
        mask = np.zeros(image.shape[:2], "uint8")
        for pose in grid:
            corners = pose[[y, y, y + h - 1, y + h - 1], [x, x + w - 1, x + w - 1, x]]
            cv.fillConvexPoly(mask, np.rint(corners).astype("int32"), 1)
        return mask > 0
