"""Check whether training on smaller mistakes changes transfer."""

import json
from pathlib import Path

import torch

from boundary_chain_report import data, edited, gate, growth_bands
from boundary_strip_report import changes
from boundary_support_shift import fitted
from normal_parts.live_evaluate import report


def results(before, rows):
    for seed in (42, 7):
        for kind, net in (("original", gate(seed)), ("fine", fitted(seed))):
            for minimum in range(1, 5):
                for cap in (False, True):
                    out = edited(before, rows, minimum, model=net, cap=cap)
                    stats = report(out)
                    physical = stats["all"]["structural_anomalies"]
                    groups = stats["products"]
                    yield [
                        seed,
                        kind,
                        minimum,
                        cap,
                        stats["passed"],
                        *[
                            round(x, 4)
                            for x in (
                                physical["pooled"],
                                physical["mean"],
                                groups["pushpins"]["structural_anomalies"]["mean"],
                                groups["splicing_connectors"]["structural_anomalies"][
                                    "mean"
                                ],
                            )
                        ],
                        changes(before, out, True)[-1],
                    ]


if __name__ == "__main__":
    torch.set_num_threads(1)
    for line in Path("boundary_support_shift.txt").read_text().splitlines():
        seed, (inner, complete) = json.loads(line)
        print(seed, len(inner), len(complete), growth_bands(inner + complete))
    for row in results(*data()):
        print(*row)
