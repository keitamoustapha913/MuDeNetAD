"""Fit normal parts, save the learned regions, and evaluate or predict a photograph."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import BIN, histograms, load_mask, metrics, summarize

from .data import load_normals, read
from .detector import Detector


def save_image(path, im):
    path.parent.mkdir(exist_ok=True, parents=True)
    if not cv.imwrite(str(path), im):
        raise OSError(path)


def run(args):
    torch.set_num_threads(2)
    cv.setNumThreads(1)
    root = args.root
    out = args.output
    out.mkdir(exist_ok=True, parents=True)
    normal = load_normals(root / "train/good")
    if args.transfer:
        from .transfer import fit

        model = fit(normal, args.seed)
    else:
        model = Detector.fit(normal, args.seed)
    validation = load_normals(root / "validation/good")
    model.calibrate(validation)
    if hasattr(model, "boxes"):
        overview = np.uint8(np.mean(normal, 0))
        for x, y, w, h in model.boxes:
            cv.rectangle(overview, (x, y), (x + w, y + h), (0, 255, 255), 2)
        save_image(out / "regions.png", overview)
        info = {
            "seed": args.seed,
            "train_images": len(normal),
            "validation_images": len(validation),
            "regions": model.boxes,
            "relations": not args.no_relations,
        }
    else:
        overview = np.uint8(np.mean(model.avg, 0))
        boxes = []
        for j, a in enumerate(model.atlases):
            x, y, w, h = a.box
            boxes.append([x, y, w, h])
            cv.rectangle(overview, (x, y), (x + w, y + h), (0, 255, 255), 2)
            cv.putText(
                overview,
                str(j + 1),
                (x + 3, y + 22),
                cv.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 255),
                2,
            )
        save_image(out / "regions.png", overview)
        save_image(
            out / "slots.png",
            np.hstack(
                [
                    cv.applyColorMap(np.uint8(m * 255), cv.COLORMAP_TURBO)
                    for m in model.masks.transpose(2, 0, 1)
                ]
            ),
        )
        info = {
            "seed": args.seed,
            "train_images": len(normal),
            "validation_images": len(validation),
            "modes": len(model.avg),
            "regions": boxes,
            "relations": not args.no_relations,
            "context_gain": model.context.gain.tolist() if model.context else [],
        }
    info["model"] = type(model).__name__
    print(json.dumps(info), flush=True)
    if args.image:
        im = read(args.image)
        scores, events = model.predict(im, relations=not args.no_relations)
        encoded = np.rint(scores * 255).astype("uint8")
        save_image(out / "score.png", encoded)
        save_image(
            out / "overlay.png",
            cv.addWeighted(
                im, 0.55, cv.applyColorMap(encoded, cv.COLORMAP_TURBO), 0.45, 0
            ),
        )
        print(events)
        return
    details = {}
    groups = {}
    for group in ("good", "logical_anomalies", "structural_anomalies"):
        rows = []
        for path in sorted((root / "test" / group).glob("*.png")):
            score, events = model.predict(read(path), relations=not args.no_relations)
            score = np.rint(score * 255).astype("uint8")
            save_image(out / "maps" / group / path.name, score)
            mask = (
                np.zeros_like(score, dtype=bool)
                if group == "good"
                else load_mask(root, group, path, score.shape)
            )
            hist = histograms(score, mask)
            rows.append(hist)
            details[f"{group}/{path.stem}"] = {
                "events": events,
                "hits": int(hist[0, BIN:].sum()),
                "predicted": int(hist[:2, BIN:].sum()),
                "foreground": int(hist[0].sum()),
                **(metrics(hist) if mask.any() else {}),
            }
        groups[group] = np.stack(rows)
    info.update(
        split="all",
        results=summarize(groups),
        check=summarize({k: v[np.arange(len(v)) % 4 != 0] for k, v in groups.items()}),
        per_image=details,
    )
    print(json.dumps(info["results"], indent=2))
    (out / "report.json").write_text(json.dumps(info, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--image", type=Path)
    parser.add_argument("--no-relations", action="store_true")
    parser.add_argument("--transfer", action="store_true")
    run(parser.parse_args())
