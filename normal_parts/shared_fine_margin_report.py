"""Evaluate margin sampling under a fixed photo decision and two pixel cutoffs."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .shared_fine_decode import Detail
from .shared_fine_decode_report import contexts, inputs
from .shared_fine_margin import audit, logits, train
from .shared_tally_gate import gate, scale_maps
from .shared_texture_consistency_report import add, summary


def evaluate(root, data, source=contexts):
    parts, extra, refs, edits, images, test, shapes = data
    n = len(parts[1])
    detail = Detail(refs)
    archive = Path("shared_fine_decode_results.txt").read_text().splitlines()
    for seed, raw, modified in source(parts, extra):
        context = scale_maps(raw, 32)[32:]
        synthetic = scale_maps(torch.cat([raw[:32], modified]), 32)[32:]
        alarms = (
            gate(context, context.flatten(1).amax(1), n)[2].flatten(1).any(1).tolist()
        )
        models = train(detail, edits, extra[1], synthetic, seed)
        healthy = torch.stack(
            [logits(detail, models, im, c) for im, c in zip(images[:n], context[:n])], 1
        )
        cutoff = healthy.flatten(1).quantile(0.999, dim=1)
        del healthy
        rows = {}
        for i, path in enumerate(test):
            shape = shapes[i]
            masks = {}
            if alarms[i]:
                z = logits(detail, models, images[n + i], context[n + i])
            for j, name in enumerate(models):
                for key, level in [(name, 0.0), (name + "_cal", cutoff[j])]:
                    masks[key] = (
                        cv.resize(
                            (z[j] > level).numpy().astype("uint8"),
                            shape[::-1],
                            interpolation=cv.INTER_NEAREST,
                        ).astype(bool)
                        if alarms[i]
                        else np.zeros(shape, bool)
                    )
            label = path.parent.name
            truth = (
                load_mask(root, label, path, shape)
                if label != "good"
                else np.zeros(shape, bool)
            )
            add(rows, label, truth, masks)
        prefix = f"{root.name} net{seed}"
        lines = list(summary(prefix, rows))
        if lines[0] not in archive:
            raise ValueError(f"Archived baseline changed: {lines[0]}")
        for key, group in rows.items():
            for kind in ("logical_anomalies", "structural_anomalies"):
                *counts, precision, recall = audit(group, alarms, kind)
                lines.append(
                    f"{prefix} {key} {kind} "
                    + " ".join(map(str, counts))
                    + f" {precision:.3f} {recall:.3f}"
                )
        print(*lines, sep="\n", flush=True)


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for root in map(Path, sys.argv[1:]):
        evaluate(root, inputs(root))
