"""Compare learned and raw memories of strong normal peaks."""

import numpy as np

from fine_context import tiles
from peak_counterpart_check import evaluate, run
from peak_discriminator import fit, peaks, prepare, training_rows
from peak_memory import encode, responses
from tile_expectation import colors


def check(root, images, control):
    bank, mean, scale = prepare(root)

    examples = np.concatenate(
        list(training_rows(bank, np.random.default_rng(42))), axis=1
    )
    del bank
    models = {s: fit(examples, s) for s in (42, 7)}
    memory = encode(examples[0], models)

    def measure(image):
        observed = colors(tiles(image)[None]).numpy()[0]
        field, y, x = peaks(observed, mean, scale)
        return (
            field,
            y,
            x,
            responses(observed, mean, scale, field, y, x, memory, models),
        )

    return evaluate(root, images, control, measure)


if __name__ == "__main__":
    run(check)
