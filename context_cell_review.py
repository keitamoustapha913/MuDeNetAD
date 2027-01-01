"""Single-photo inference with silhouette separation and bend agreement."""

from context_bend import BendReview, patches
from context_cell_damage import CellDamageInspector
from context_cells import collect
from context_density import project
from context_pairs import cells, scores
from context_unmix import balanced, crops, learn, proposals


class ReviewedCells:
    def __init__(self, train, valid, seed):
        self.inspector = CellDamageInspector(train, valid, seed)
        base = self.inspector.base
        self.layout = base.layout
        self.region = self.inspector.region
        self.separator = learn(
            crops(train, cells(train, self.layout)[2]),
            self.layout[1] / 255,
            seed,
            stretch="oval",
        )
        (bank, rows), (held, _) = [
            patches(collect(images, self.layout, True, True)[0], self.region)
            for images in (train, valid)
        ]
        self.bend = BendReview(
            bank,
            held,
            self.region,
            rows,
            base.shape,
            self.inspector.completion.cutoff,
            seed,
        )

    def review(self, image, original):
        batch = image[None]
        if not original.any():
            tiles, sites = collect(batch, self.layout, True, True)
            masks = self.bend.predict(patches(tiles, self.region)[0], sites)
            return project(masks[0], original.shape) if 0 in masks else original
        tiles, areas, sites = cells(batch, self.layout)
        if (areas < 3).any():
            return original
        base = self.inspector.base
        flags = scores(base.counter, tiles) > base.limit
        if flags.sum() != 1:
            return original
        site = sites[flags.argmax()]
        mask = proposals(self.separator, batch, [site], self.layout[1])[-1][0]
        candidate = project(mask, original.shape)
        if balanced(int(original.sum()), int(candidate.sum()), 1):
            return candidate
        return original

    def predict(self, image, output_shape):
        return self.review(image, self.inspector.predict(image, output_shape))
