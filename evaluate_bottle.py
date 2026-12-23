"""Evaluate bottle component predictions, using masks only after inference."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
from PIL import Image
from scipy.integrate import trapezoid

from bottle_parts import BottleParts, read

THRESHOLD = 0.625
BIN = int(np.ceil(THRESHOLD * 255))


def histograms(score, mask):
    # Quantize once, then use exact histogram ranks of the stored uint8 map.
    pos, neg = [np.bincount(score[sel], minlength=256) for sel in (mask, ~mask)]
    _count, regions = cv.connectedComponents(mask.astype("uint8"))
    area = np.bincount(regions.ravel())
    pro = np.bincount(score[mask], weights=1 / area[regions[mask]], minlength=256)
    return np.stack((pos, neg, pro))


def metrics(hist):
    tp, fp, overlap = np.cumsum(hist[:, ::-1], axis=1)
    recall, fpr, pro = tp / tp[-1], fp / fp[-1], overlap / overlap[-1]
    precision = tp / np.maximum(tp + fp, 1)
    auroc = trapezoid(np.r_[0, recall], np.r_[0, fpr])
    ap = np.dot(precision, np.diff(np.r_[0, recall]))
    x, y = np.r_[0, fpr], np.r_[0, pro]
    cut = x <= 0.30
    aupro = trapezoid(np.r_[y[cut], np.interp(0.30, x, y)], np.r_[x[cut], 0.30]) / 0.30
    idx = 255 - BIN
    return {
        "dice": 2 * tp[idx] / (tp[-1] + tp[idx] + fp[idx]),
        "precision": precision[idx],
        "recall": recall[idx],
        "iou": tp[idx] / (tp[-1] + fp[idx]),
        "pixel_auroc": auroc,
        "pixel_ap": ap,
        "aupro_30": aupro,
    }


def load_mask(root, group, path, shape):
    folder = root / "ground_truth" / group / path.stem
    # Exported masks have a matching file stem and an extra review overlay.
    files = sorted(f for f in folder.glob("*.png") if not f.stem.endswith("_overlay"))
    if not files:
        raise FileNotFoundError(folder)
    mask = np.zeros(shape, dtype=bool)
    for f in files:
        with Image.open(f) as im:
            mask |= (
                np.asarray(
                    im.convert("L").resize(shape[::-1], Image.Resampling.NEAREST)
                )
                > 0
            )
    if not mask.any():
        raise ValueError(f"Empty annotation for {path}")
    return mask


def run(root, split, relations, output, maps=None, closed_set=False, surface=True):
    cv.setNumThreads(1)
    training = sorted((root / "train/good").glob("*.png"))
    model = BottleParts([read(f) for f in training])
    groups = {}
    detail = {}
    for group in ("good", "logical_anomalies", "structural_anomalies"):
        rows = []
        for i, path in enumerate(sorted((root / "test" / group).glob("*.png"))):
            if split != "all" and (i % 4 == 0) != (split == "dev"):
                continue
            score, (events, *_) = model.predict(
                read(path), relations, closed_set, surface=surface
            )
            score = np.rint(score * 255).astype("uint8")
            if maps:
                (maps / group).mkdir(parents=True, exist_ok=True)
                if not cv.imwrite(str(maps / group / path.name), score):
                    raise OSError("Unable to write score map")
            mask = (
                np.zeros_like(score, dtype=bool)
                if group == "good"
                else load_mask(root, group, path, score.shape)
            )
            hist = histograms(score, mask)
            rows.append(hist)
            detail[f"{group}/{path.stem}"] = dict(
                events=events,
                foreground=int(hist[0].sum()),
                predicted=int(hist[:2, BIN:].sum()),
                hits=int(hist[0, BIN:].sum()),
                **(metrics(hist) if mask.any() else {}),
            )
        groups[group] = np.stack(rows)
    report = summarize(groups)
    check = (
        summarize({k: v[np.arange(len(v)) % 4 != 0] for k, v in groups.items()})
        if split == "all"
        else None
    )
    print(json.dumps(report, indent=2))
    if output:
        output.write_text(
            json.dumps(
                {
                    "train_images": len(training),
                    "split": split,
                    "relations": relations,
                    "closed_set": closed_set,
                    "surface": surface,
                    "results": report,
                    "check": check,
                    "per_image": detail,
                },
                indent=2,
            )
        )


def summarize(groups):
    report = {}
    for group in ("logical_anomalies", "structural_anomalies", "combined"):
        selected = (
            [groups["good"], groups[group]]
            if group != "combined"
            else list(groups.values())
        )
        hist = np.concatenate(selected)
        # Rank images by the average of their highest 0.1% of pixel scores.
        counts = hist[:, :2].sum(axis=1)[:, ::-1].cumsum(axis=1)
        n = int(np.ceil(counts[0, -1] * 0.001))
        ranks = np.minimum(counts[:, :-1], n).sum(axis=1) / n
        good = len(groups["good"])
        diff = ranks[good:, None] - ranks[None, :good]
        per = hist[good:]
        hit = per[:, 0, BIN:].sum(axis=1)
        dice = 2 * hit / (per[:, 0].sum(axis=1) + per[:, :2, BIN:].sum(axis=(1, 2)))
        report[group] = dict(
            images=len(hist),
            image_auroc=float((diff > 0).mean() + 0.5 * (diff == 0).mean()),
            macro_anomaly_dice=dice.mean(),
            **metrics(hist.sum(axis=0)),
        )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--split", choices=["dev", "check", "all"], default="dev")
    parser.add_argument("--no-relations", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--maps", type=Path)
    parser.add_argument("--closed-set", action="store_true")
    parser.add_argument(
        "--no-surface",
        action="store_true",
        help="Reproduce the original fixed-region detector",
    )
    args = parser.parse_args()
    run(
        args.root,
        args.split,
        not args.no_relations,
        args.output,
        args.maps,
        args.closed_set,
        not args.no_surface,
    )
