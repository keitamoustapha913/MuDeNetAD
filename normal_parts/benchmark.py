"""Refit the same normal-only pipeline for each supplied directory and seed."""

import argparse
import json
from pathlib import Path

from .audit import GOALS
from .unified import OPTIONS, evaluate

FEATURES = {
    "predict_layout": True,
    "respect_surplus": True,
    "learn_joins": True,
    "region_evidence": True,
    "learn_direction": True,
}


def summarize(runs):
    """Check all pooled and per-defect results and count repeated misses."""
    if not runs:
        raise ValueError("No product runs")
    seeds = set(next(iter(runs.values())))
    if not seeds:
        raise ValueError("No seeds")
    summary = {}
    for product, records in runs.items():
        if set(records) != seeds:
            raise ValueError(f"Incomplete seeds for {product}")
        reference = None
        for seed, record in records.items():
            if str(record["seed"]) != seed:
                raise ValueError(f"Incorrect seed for {product}")
            counts = record["counts"]
            if len(counts) != record["test_images"]:
                raise ValueError(f"Incomplete counts for {product}")
            truth = {}
            for key, (hits, predicted, foreground) in counts.items():
                group = key.split("/")[0]
                if (
                    group not in ("logical_anomalies", "structural_anomalies", "good")
                    or not 0 <= hits <= min(predicted, foreground)
                    or (group == "good") != (foreground == 0)
                ):
                    raise ValueError(f"Invalid counts for {product}/{key}")
                truth[key] = foreground
            if reference is not None and truth != reference:
                raise ValueError(f"Ground truth differs across seeds for {product}")
            reference = truth
            for group, threshold in GOALS.items():
                rows = [
                    v
                    for k, v in counts.items()
                    if group == "combined" or k.startswith(("good/", group + "/"))
                ]
                individual = [2 * h / (p + t) for h, p, t in rows if t]
                if not individual:
                    raise ValueError(f"No defects for {product}/{group}")
                h, p, t = map(sum, zip(*rows))
                dice = 2 * h / (p + t)
                metrics = record["results"][group]
                if (
                    [metrics[k] for k in ("hits", "predicted", "foreground")]
                    != [h, p, t]
                    or metrics["images"] != len(rows)
                    or metrics["defective_images"] != len(individual)
                    or abs(metrics["dice"] - dice) > 1e-12
                    or abs(
                        metrics["macro_anomaly_dice"]
                        - sum(individual) / len(individual)
                    )
                    > 1e-12
                    or metrics["zero_overlap"] != individual.count(0)
                    or metrics["passed"] != (dice > threshold)
                ):
                    raise ValueError(f"Metric mismatch for {product}/{seed}/{group}")
        summary[product] = {
            "test_images": len(reference),
            "defective_images": sum(t > 0 for t in reference.values()),
            "missed_at_every_seed": sorted(
                k
                for k, t in reference.items()
                if t and all(r["counts"][k][0] == 0 for r in records.values())
            ),
            "below_half_at_every_seed": sorted(
                k
                for k, t in reference.items()
                if t
                and all(
                    4 * r["counts"][k][0] < r["counts"][k][1] + t
                    for r in records.values()
                )
            ),
        }
    return summary


def archive(runs, *, features=FEATURES):
    return {
        "options": {**OPTIONS, **features},
        "counts_format": ["hits", "predicted", "foreground"],
        "summary": summarize(runs),
        "runs": runs,
    }


def run(
    roots,
    seeds,
    *,
    context_views=False,
    check_attachments=False,
    learn_continuation=False,
    rank_frames=False,
    learn_rings=False,
    learn_stripes=False,
    learn_rims=False,
    complete_ends=False,
    check_spare=False,
    learn_displacement=False,
    profile_interface=False,
    learn_interface=False,
    learn_contrast_surface=False,
    learn_bands=False,
    learn_film=False,
    recover_film=False,
    learn_mixtures=False,
    learn_traces=False,
    learn_tails=False,
    learn_zone_counts=False,
    learn_sections=False,
    learn_registered_color=False,
    learn_outline=False,
    cross_fit_links=False,
):
    features = dict(FEATURES)
    if cross_fit_links:
        if not context_views:
            raise ValueError("Cross-fitting requires context views")
        features["cross_fit_links"] = True
    if check_attachments:
        features["check_attachments"] = True
    if learn_continuation:
        features["learn_continuation"] = True
    if rank_frames:
        features["rank_frames"] = True
    if learn_rings:
        features["learn_rings"] = True
    if learn_stripes:
        features["learn_stripes"] = True
    if learn_rims:
        features["learn_rims"] = True
    if complete_ends:
        features["complete_ends"] = True
    if check_spare:
        features["check_spare"] = True
    if learn_displacement:
        features["learn_displacement"] = True
    if profile_interface:
        features["profile_interface"] = True
    if learn_interface:
        features["learn_interface"] = True
    if learn_contrast_surface:
        features["learn_contrast_surface"] = True
    if learn_bands:
        features["learn_bands"] = True
    if learn_film:
        features["learn_film"] = True
    if recover_film:
        features["recover_film"] = True
    if learn_mixtures:
        features["learn_mixtures"] = True
    if learn_traces:
        features["learn_traces"] = True
    if learn_tails:
        features["learn_tails"] = True
    if learn_zone_counts:
        features["learn_zone_counts"] = True
    if learn_sections:
        features["learn_sections"] = True
    if learn_registered_color:
        features["learn_registered_color"] = True
    if learn_outline:
        features["learn_outline"] = True
    if context_views:
        features.update(predict_views=True, conflict_pixels=True)
    if len({root.name for root in roots}) != len(roots) or len(set(seeds)) != len(
        seeds
    ):
        raise ValueError("Use unique directory names and seeds")
    runs = {}
    for root in roots:
        records = {}
        for seed in seeds:
            record = evaluate(root, seed, **features)
            if record.pop("options") != {**OPTIONS, **features}:
                raise ValueError(f"Options changed for {root} at seed {seed}")
            records[str(seed)] = record
        runs[root.name] = records
    return archive(runs, features=features)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path)
    parser.add_argument("roots", nargs="+", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 7])
    parser.add_argument(
        "--context-views",
        action="store_true",
        help="Enable learned view selection and conflict localization",
    )
    parser.add_argument("--cross-fit-links", action="store_true")
    parser.add_argument("--check-attachments", action="store_true")
    parser.add_argument("--learn-continuation", action="store_true")
    parser.add_argument("--rank-frames", action="store_true")
    parser.add_argument("--learn-rings", action="store_true")
    parser.add_argument("--learn-stripes", action="store_true")
    parser.add_argument("--learn-rims", action="store_true")
    parser.add_argument("--complete-ends", action="store_true")
    parser.add_argument("--check-spare", action="store_true")
    boundary = parser.add_mutually_exclusive_group()
    boundary.add_argument("--learn-displacement", action="store_true")
    boundary.add_argument("--profile-interface", action="store_true")
    boundary.add_argument("--learn-interface", action="store_true")
    parser.add_argument("--learn-contrast-surface", action="store_true")
    parser.add_argument("--learn-bands", action="store_true")
    parser.add_argument("--learn-film", action="store_true")
    parser.add_argument("--recover-film", action="store_true")
    parser.add_argument("--learn-mixtures", action="store_true")
    parser.add_argument("--learn-traces", action="store_true")
    parser.add_argument("--learn-tails", action="store_true")
    parser.add_argument("--learn-zone-counts", action="store_true")
    parser.add_argument("--learn-sections", action="store_true")
    parser.add_argument("--learn-registered-color", action="store_true")
    parser.add_argument("--learn-outline", action="store_true")
    args = parser.parse_args()
    if args.result.exists():
        parser.error("Choose an unused result file")
    output = run(
        args.roots,
        args.seeds,
        context_views=args.context_views,
        cross_fit_links=args.cross_fit_links,
        check_attachments=args.check_attachments,
        learn_continuation=args.learn_continuation,
        rank_frames=args.rank_frames,
        learn_rings=args.learn_rings,
        learn_stripes=args.learn_stripes,
        learn_rims=args.learn_rims,
        complete_ends=args.complete_ends,
        check_spare=args.check_spare,
        learn_displacement=args.learn_displacement,
        profile_interface=args.profile_interface,
        learn_interface=args.learn_interface,
        learn_contrast_surface=args.learn_contrast_surface,
        learn_bands=args.learn_bands,
        learn_film=args.learn_film,
        recover_film=args.recover_film,
        learn_mixtures=args.learn_mixtures,
        learn_traces=args.learn_traces,
        learn_tails=args.learn_tails,
        learn_zone_counts=args.learn_zone_counts,
        learn_sections=args.learn_sections,
        learn_registered_color=args.learn_registered_color,
        learn_outline=args.learn_outline,
    )
    raw = json.dumps(output, allow_nan=False, separators=(",", ":"))
    with args.result.open("x") as stream:
        stream.write(raw + "\n")
    print(json.dumps(output["summary"], indent=2))
