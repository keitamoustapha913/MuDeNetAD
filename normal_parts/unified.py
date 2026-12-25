"""Evaluate one fixed configuration with an in-memory PNG recount."""

import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import cv2 as cv
import numpy as np

from localization_metrics import BIN, load_mask

from .__main__ import run
from .audit import GOALS

OPTIONS = {
    "shared_components": True,
    "patch_search": True,
    "recover_pair": True,
    "aligned_types": True,
    "aligned_surplus": True,
    "isolated_texture": True,
    "local_evidence": True,
    "patch_deformation": True,
    "free_space": "direct",
    "material_field": True,
    "material_extent": True,
    "region_texture": True,
    "rank_material": True,
    "contact_occupancy": True,
    "contact_track": True,
    "vacancy": True,
    "pixel_owner": True,
}


class Recount:
    def __init__(self, root):
        self.root = root
        self.rows = {}
        self.digest = hashlib.sha256()

    def __call__(self, path, image):
        if path.name == "regions.png":
            return
        group = path.parent.name
        key = f"{group}/{path.stem}"
        if key in self.rows or image.ndim != 2 or image.dtype != np.uint8:
            raise ValueError(f"Duplicate or invalid map for {key}")
        ok, png = cv.imencode(".png", image)
        if not ok or not np.array_equal(cv.imdecode(png, -1), image):
            raise ValueError(f"PNG mismatch for {key}")
        self.digest.update(key.encode() + b"\0")
        self.digest.update(png)
        mask = (
            np.zeros_like(image, bool)
            if group == "good"
            else load_mask(self.root, group, path, image.shape)
        )
        pred = cv.imdecode(png, -1) >= BIN
        self.rows[key] = [int((pred & mask).sum()), int(pred.sum()), int(mask.sum())]
        if len(self.rows) % 100 == 0:
            print("Verified", len(self.rows), flush=True)

    def verify(self, report):
        keys = set()
        for group in ("good", "logical_anomalies", "structural_anomalies"):
            paths = list((self.root / "test" / group).glob("*.png"))
            if not paths:
                raise ValueError(f"No images in {group}")
            keys.update(f"{group}/{p.stem}" for p in paths)
        if keys != self.rows.keys() or keys != report["per_image"].keys():
            raise ValueError("Incomplete map set")
        for key, counts in self.rows.items():
            detail = report["per_image"][key]
            if counts != [detail[k] for k in ("hits", "predicted", "foreground")]:
                raise ValueError(f"Pixel mismatch for {key}")
        for group, target in GOALS.items():
            rows = [
                v
                for k, v in self.rows.items()
                if group == "combined" or k.startswith(("good/", group + "/"))
            ]
            h, p, t = map(sum, zip(*rows))
            individual = [2 * a / (b + c) for a, b, c in rows if c]
            metrics = report["results"][group]
            if (
                abs(metrics["dice"] - 2 * h / (p + t)) > 1e-12
                or abs(metrics["macro_anomaly_dice"] - np.mean(individual)) > 1e-12
            ):
                raise ValueError(f"Dice mismatch for {group}")
            metrics.update(
                hits=h,
                predicted=p,
                foreground=t,
                images=len(rows),
                defective_images=len(individual),
                zero_overlap=individual.count(0),
                passed=bool(metrics["dice"] > target),
            )
        return {
            "options": {
                **OPTIONS,
                **({"region_evidence": True} if report.get("region_evidence") else {}),
                **({"cross_fit_links": True} if report.get("cross_fit_links") else {}),
                **({"check_attachments": True} if report.get("check_attachments") else {}),
                **({"learn_continuation": True} if "continuation" in report else {}),
                **({"rank_frames": True} if "frame_rank" in report else {}),
                **({"learn_rings": True} if "rings" in report else {}),
                **({"learn_stripes": True} if "stripes" in report else {}),
                **({"learn_rims": True} if "rims" in report else {}),
                **({"complete_ends": True} if "end_completion" in report else {}),
                **({"check_spare": True} if "spare_component" in report else {}),
                **({"learn_displacement": True} if "displacements" in report else {}),
                **({"profile_interface": True} if "interface_profiles" in report else {}),
                **({"learn_interface": True} if "interfaces" in report else {}),
                **({"learn_contrast_surface": True} if "contrast_surface" in report else {}),
                **({"learn_bands": True} if "bands" in report else {}),
                **({"learn_film": True} if "film" in report else {}),
                **({"recover_film": True} if "recovered_film" in report else {}),
                **({"learn_mixtures": True} if "mixtures" in report else {}),
                **({"learn_traces": True} if "traces" in report else {}),
                **({"learn_tails": True} if "tails" in report else {}),
                **({"learn_zone_counts": True} if "zone_counts" in report else {}),
                **({"learn_sections": True} if "sections" in report else {}),
                **({"learn_registered_color": True} if "registered_color" in report else {}),
                **({"learn_outline": True} if "outline" in report else {}),
                **({"learn_direction": True} if report.get("learn_direction") else {}),
                **({"learn_joins": True} if report.get("learn_joins") else {}),
                **({"respect_surplus": True} if report.get("respect_surplus") else {}),
                **({"conflict_pixels": True} if "conflict_pixels" in report else {}),
                **({"predict_views": True} if "view_prediction" in report else {}),
                **({"predict_layout": True} if "layout_prediction" in report else {}),
            },
            **(
                {"region_limit": report["region_limit"]}
                if "region_limit" in report
                else {}
            ),
            **({"continuation": report["continuation"]} if "continuation" in report else {}),
            **({"frame_rank": report["frame_rank"]} if "frame_rank" in report else {}),
            **({"rings": report["rings"]} if "rings" in report else {}),
            **({"stripes": report["stripes"]} if "stripes" in report else {}),
            **({"rims": report["rims"]} if "rims" in report else {}),
            **({"end_completion": report["end_completion"]} if "end_completion" in report else {}),
            **({"spare_component": report["spare_component"]} if "spare_component" in report else {}),
            **({"displacements": report["displacements"]} if "displacements" in report else {}),
            **({"interface_profiles": report["interface_profiles"]} if "interface_profiles" in report else {}),
            **({"interfaces": report["interfaces"]} if "interfaces" in report else {}),
            **({"contrast_surface": report["contrast_surface"]} if "contrast_surface" in report else {}),
            **({"bands": report["bands"]} if "bands" in report else {}),
            **({"film": report["film"]} if "film" in report else {}),
            **({"recovered_film": report["recovered_film"]} if "recovered_film" in report else {}),
            **({"mixtures": report["mixtures"]} if "mixtures" in report else {}),
            **({"traces": report["traces"]} if "traces" in report else {}),
            **({"tails": report["tails"]} if "tails" in report else {}),
            **({"zone_counts": report["zone_counts"]} if "zone_counts" in report else {}),
            **({"sections": report["sections"]} if "sections" in report else {}),
            **({"registered_color": report["registered_color"]} if "registered_color" in report else {}),
            **({"outline": report["outline"]} if "outline" in report else {}),
            **({"direction": report["direction"]} if "direction" in report else {}),
            **({"join": report["join"]} if "join" in report else {}),
            **(
                {"view_prediction": report["view_prediction"]}
                if "view_prediction" in report
                else {}
            ),
            **(
                {"conflict_pixels": report["conflict_pixels"]}
                if "conflict_pixels" in report
                else {}
            ),
            "layout_prediction": report.get("layout_prediction"),
            "seed": report["seed"],
            "method": report["inventory_method"],
            "train_images": report["train_images"],
            "validation_images": report["validation_images"],
            "test_images": len(keys),
            "png_sha256": self.digest.hexdigest(),
            "results": report["results"],
            "counts": self.rows,
        }


def evaluate(
    root,
    seed,
    *,
    conflict_pixels=False,
    predict_views=False,
    predict_layout=False,
    respect_surplus=False,
    cross_fit_links=False,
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
    learn_direction=False,
    learn_joins=False,
    region_evidence=False,
):
    if sum((profile_interface, learn_interface, learn_displacement)) > 1:
        raise ValueError("Choose only one material interface model")
    if cross_fit_links and not predict_views:
        raise ValueError("Cross-fitting requires view prediction")
    if conflict_pixels and not predict_views:
        raise ValueError("Conflict localization requires view prediction")
    audit = Recount(root)
    config = SimpleNamespace(
        root=root,
        output=Path("."),
        seed=seed,
        portion="all",
        conflict_pixels=conflict_pixels,
        predict_views=predict_views,
        predict_layout=predict_layout,
        region_evidence=region_evidence,
        cross_fit_links=cross_fit_links,
        check_attachments=check_attachments,
        learn_continuation=learn_continuation,
        rank_frames=rank_frames,
        learn_rings=learn_rings,
        learn_stripes=learn_stripes,
        learn_rims=learn_rims,
        complete_ends=complete_ends,
        check_spare=check_spare,
        learn_displacement=learn_displacement,
        profile_interface=profile_interface,
        learn_interface=learn_interface,
        learn_contrast_surface=learn_contrast_surface,
        learn_bands=learn_bands,
        learn_film=learn_film,
        recover_film=recover_film,
        learn_mixtures=learn_mixtures,
        learn_traces=learn_traces,
        learn_tails=learn_tails,
        learn_zone_counts=learn_zone_counts,
        learn_sections=learn_sections,
        learn_registered_color=learn_registered_color,
        learn_outline=learn_outline,
        learn_direction=learn_direction,
        learn_joins=learn_joins,
        respect_surplus=respect_surplus,
        composition=False,
        no_relations=False,
        image=None,
        **OPTIONS,
    )
    return audit.verify(run(config, emit=audit))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("result", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--conflict-pixels", action="store_true")
    parser.add_argument("--predict-views", action="store_true")
    parser.add_argument("--predict-layout", action="store_true")
    parser.add_argument("--respect-surplus", action="store_true")
    parser.add_argument("--learn-joins", action="store_true")
    parser.add_argument("--region-evidence", action="store_true")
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
    parser.add_argument("--learn-direction", action="store_true")
    args = parser.parse_args()
    if args.result.exists():
        parser.error("Choose an unused result file")
    result = evaluate(
        args.root,
        args.seed,
        conflict_pixels=args.conflict_pixels,
        predict_views=args.predict_views,
        predict_layout=args.predict_layout,
        region_evidence=args.region_evidence,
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
        learn_direction=args.learn_direction,
        learn_joins=args.learn_joins,
        respect_surplus=args.respect_surplus,
    )
    raw = json.dumps(result, allow_nan=False, separators=(",", ":"))
    with args.result.open("x") as f:
        f.write(raw + "\n")
    print(
        args.result, result["method"], [m["dice"] for m in result["results"].values()]
    )
