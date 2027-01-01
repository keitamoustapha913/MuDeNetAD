"""Combine cell inventory, component completion and low-contrast extension checks."""

from context_cell_inspector import CellInspector
from context_cells import collect
from context_completion import Completion, learn
from context_density import project
from context_tail import extension, predict, samples
from context_tail import learn as train_extension


class CellDamageInspector:
    def __init__(self, train, valid, seed):
        self.base = CellInspector(train, valid, seed)
        self.completion = Completion(train, valid, self.base.layout)
        self.encoder = learn(self.completion.bank, seed)
        train_tiles, _ = collect(train, self.base.layout, True, True)
        valid_tiles, _ = collect(valid, self.base.layout, True, True)
        self.region = extension(train_tiles, self.base.layout[1])
        self.extension = train_extension(samples(train_tiles, self.region), seed)
        self.valid = samples(valid_tiles, self.region)

    def predict(self, image, output_shape):
        mask = self.base.predict(image, output_shape)
        if mask.any():
            return mask
        repair = self.completion.infer(image[None], self.encoder, brightness=True)
        if 0 in repair and repair[0].any():
            return project(repair[0], output_shape)
        tiles, sites = collect(image[None], self.base.layout, True, True)
        _, (_, _, confirmed) = predict(
            self.extension,
            self.valid,
            samples(tiles, self.region),
            sites,
            self.region,
            self.base.shape,
            self.completion.cutoff,
        )
        return project(confirmed[0], output_shape) if 0 in confirmed else mask
