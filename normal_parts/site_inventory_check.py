"""Measure the shared predictor on all defect types, including healthy false positives."""

import argparse
import csv
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import load_normals, read
from .site_inventory import Inventory
from .site_inventory_audit import HEADER
from .site_wave import WaveReview


def metrics(rows):
    """Rows hold class, predicted area, annotated area and intersection."""
    totals = {}
    for group in ("logical_anomalies", "structural_anomalies", "combined"):
        subset = [
            (p, a, i)
            for name, p, a, i in rows
            if name == "good" or group == "combined" or name == group
        ]
        area = sum(p + a for p, a, i in subset)
        defects = [(p, a, i) for p, a, i in subset if a]
        if not defects:
            continue
        totals[group] = {
            "pooled": round(200 * sum(i for _, _, i in subset) / area, 3),
            "mean": round(
                sum(200 * i / (p + a) for p, a, i in defects) / len(defects), 3
            ),
            "misses": sum(int(i == 0) for _, _, i in defects),
            "defects": len(defects),
        }
    totals["healthy_alarms"] = sum(
        int(p > 0) for name, p, _, _ in rows if name == "good"
    )
    totals["healthy"] = sum(name == "good" for name, *_ in rows)
    return totals


def check(
    root,
    seed,
    *,
    records=None,
    exchange=False,
    local=False,
    partial=False,
    unseen=False,
    axis=False,
    axis_paths=False,
    fragment=False,
    extra_shape=False,
    break_check=False,
    site_completion=False,
    color_fringe=False,
    surface_patch=False,
    recolored=False,
    unassigned=False,
    interior=False,
    bare_ends=False,
    end_profile=False,
    tip_rank=False,
    patch_memory=False,
    outline_core=False,
    ragged_edge=False,
    wave_mode=None,
    arc_gap=False,
    arc_search=False,
    arc_review=None,
    radial_scale=None,
    outline=None,
    edges=False,
    color_extent=False,
    color_reach=False,
    pair_review=False,
    short_extra=False,
    opening_review=False,
    surface_loss=False,
    turn_review=False,
    redirect=False,
    occlusion=False,
    surplus_type=False,
    deficit_review=False,
    accessible_area=False,
    color_choice=False,
    aperture=False,
    paired_boundary=False,
    arc_texture=False,
    dim_span=False,
    dim_mask=False,
    smooth_span=None,
    rim_color=None,
    span_texture=False,
    span_residual=False,
    span_path=None,
    aligned_support=False,
    part_detail=None,
    span_detail=False,
    contact=False,
    moving_surface=False,
    oriented_mark=False,
    dark_fraction=None,
    chroma_field=None,
    relief=False,
    radial_cut=False,
    wire_profile=None,
    link_edit=False,
    expansion=False,
    contrast=False,
    spread=False,
    scuff=False,
    stroke=False,
    origin=None,
    depletion=None,
    stable_range=None,
    fine_change=False,
    overlay=False,
    zone=False,
    mix_range=False,
    material_reconstruction=False,
    texture_loss=False,
    variant_spread=False,
    shine=False,
    foreground=False,
    motion_interior=False,
    motion_context=False,
    motion_frame=False,
    partner=None,
    occupancy=None,
    link_cells=None,
    faint_opening=None,
):
    train = load_normals(root / "train/good")
    validation = load_normals(root / "validation/good")
    model = Inventory.learn(
        train,
        validation,
        seed,
        patterns=True,
        presence=True,
        motion=True,
        exchange=exchange,
        local=local,
        partial=partial,
        unseen=unseen,
        axis=axis,
        axis_paths=axis_paths,
        fragment=fragment,
        extra_shape=extra_shape,
        break_check=break_check,
        site_completion=site_completion,
        color_fringe=color_fringe,
        surface_patch=surface_patch,
        recolored=recolored,
        unassigned=unassigned,
        interior=interior,
        bare_ends=bare_ends,
        end_profile=end_profile,
        tip_rank=tip_rank,
        patch_memory=patch_memory,
        outline_core=outline_core,
        ragged_edge=ragged_edge,
        wave_mode=wave_mode,
        arc_gap=arc_gap,
        arc_search=arc_search,
        arc_review=arc_review,
        radial_scale=radial_scale,
        outline=outline,
        edges=edges,
        color_extent=color_extent,
        color_reach=color_reach,
        pair_review=pair_review,
        short_extra=short_extra,
        opening_review=opening_review,
        surface_loss=surface_loss,
        turn_review=turn_review,
        redirect=redirect,
        occlusion=occlusion,
        surplus_type=surplus_type,
        deficit_review=deficit_review,
        accessible_area=accessible_area,
        color_choice=color_choice,
        aperture=aperture,
        paired_boundary=paired_boundary,
        arc_texture=arc_texture,
        dim_span=dim_span,
        dim_mask=dim_mask,
        smooth_span=smooth_span,
        rim_color=rim_color,
        span_texture=span_texture,
        span_residual=span_residual,
        span_path=span_path,
        aligned_support=aligned_support,
        part_detail=part_detail,
        span_detail=span_detail,
        contact=contact,
        moving_surface=moving_surface,
        oriented_mark=oriented_mark,
        dark_fraction=dark_fraction,
        chroma_field=chroma_field,
        relief=relief,
        radial_cut=radial_cut,
        wire_profile=wire_profile,
        link_edit=link_edit,
        expansion=expansion,
        contrast=contrast,
        spread=spread,
        scuff=scuff,
        stroke=stroke,
        origin=origin,
        depletion=depletion,
        stable_range=stable_range,
        fine_change=fine_change,
        overlay=overlay,
        zone=zone,
        mix_range=mix_range,
        material_reconstruction=material_reconstruction,
        texture_loss=texture_loss,
        variant_spread=variant_spread,
        shine=shine,
        foreground=foreground,
        motion_interior=motion_interior,
        motion_context=motion_context,
        motion_frame=motion_frame,
        partner=partner,
        occupancy=occupancy,
        link_cells=link_cells,
        faint_opening=faint_opening,
    )
    if model is None:
        print(root.name, seed, "abstain", flush=True)
        return None
    print(root.name, seed, type(model.model).__name__, flush=True)
    rows = []
    for group in ("good", "logical_anomalies", "structural_anomalies"):
        paths = sorted((root / "test" / group).glob("*.png"))
        if not paths:
            raise ValueError(f"No test photos in {root}/test/{group}")
        for path in paths:
            image = read(path)
            mask = model.predict(image)
            if mask.shape != image.shape[:2] or mask.dtype != bool:
                raise ValueError(f"Expected a boolean pixel mask for {path}")
            truth = (
                np.zeros_like(mask)
                if group == "good"
                else load_mask(root, group, path, mask.shape)
            )
            if group != "good" and not truth.any():
                raise ValueError(f"Empty annotation for {path}")
            rows.append(
                (group, int(mask.sum()), int(truth.sum()), int((mask & truth).sum()))
            )
            if records is not None:
                records.append((seed, group, path.stem, *rows[-1][1:]))
    print(root.name, seed, metrics(rows), flush=True)
    return rows


def save_counts(directory, records):
    if any({row[0] for row in rows} != {42, 7} for rows in records.values()):
        raise ValueError("Incomplete evaluation, no counts saved")
    directory.mkdir(parents=True, exist_ok=True)
    for product, rows in records.items():
        with (directory / f"{product}.csv").open("x", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(HEADER)
            writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    parser.add_argument(
        "--counts-dir",
        type=Path,
        help="Write one CSV per product after both seeds complete",
    )
    parser.add_argument("--exchange", action="store_true")
    parser.add_argument("--local", action="store_true")
    parser.add_argument("--partial", action="store_true")
    parser.add_argument("--unseen", action="store_true")
    parser.add_argument("--axis", action="store_true")
    parser.add_argument("--axis-paths", action="store_true")
    parser.add_argument("--fragment", action="store_true")
    parser.add_argument("--extra-shape", action="store_true")
    parser.add_argument("--break-check", action="store_true")
    parser.add_argument("--site-completion", action="store_true")
    parser.add_argument("--color-fringe", action="store_true")
    parser.add_argument("--surface-patch", action="store_true")
    parser.add_argument("--recolored", action="store_true")
    parser.add_argument("--unassigned", action="store_true")
    parser.add_argument("--interior", action="store_true")
    parser.add_argument("--bare-ends", action="store_true")
    parser.add_argument("--end-profile", action="store_true")
    parser.add_argument("--tip-rank", action="store_true")
    parser.add_argument("--patch-memory", action="store_true")
    parser.add_argument("--outline-core", action="store_true")
    parser.add_argument("--ragged-edge", action="store_true")
    parser.add_argument("--wave-mode", choices=WaveReview.modes)
    parser.add_argument("--arc-gap", action="store_true")
    parser.add_argument("--arc-search", action="store_true")
    parser.add_argument("--arc-review", choices=("direct", "neural", "joint"))
    parser.add_argument("--radial-scale", choices=("direct", "learned"))
    parser.add_argument("--outline", choices=("stat", "learned"))
    parser.add_argument("--link-cells", choices=("direct", "learned"))
    parser.add_argument(
        "--occupancy", choices=("radius", "learned", "learned-area", "learned-depth")
    )
    parser.add_argument("--partner", choices=("direct", "learned"))
    parser.add_argument("--spread", action="store_true")
    parser.add_argument("--scuff", action="store_true")
    parser.add_argument("--stroke", action="store_true")
    parser.add_argument("--origin", choices=("learned", "direct"))
    parser.add_argument("--depletion", choices=("learned", "direct"))
    parser.add_argument("--overlay", action="store_true")
    parser.add_argument("--zone", action="store_true")
    parser.add_argument("--mix-range", action="store_true")
    parser.add_argument("--material-reconstruction", action="store_true")
    parser.add_argument(
        "--texture-loss", choices=("direct", "learned", "neural", "paired", "fused")
    )
    parser.add_argument("--variant-spread", action="store_true")
    parser.add_argument(
        "--shine", nargs="?", const="direct", choices=("direct", "learned")
    )
    parser.add_argument("--fine-change", action="store_true")
    parser.add_argument("--stable-range", choices=("direct", "learned"))
    parser.add_argument("--foreground", action="store_true")
    parser.add_argument("--motion-interior", action="store_true")
    parser.add_argument("--motion-context", action="store_true")
    parser.add_argument("--motion-frame", action="store_true")
    parser.add_argument("--contrast", action="store_true")
    parser.add_argument("--span-path", choices=("direct", "learned", "both"))
    parser.add_argument("--span-detail", action="store_true")
    parser.add_argument("--contact", action="store_true")
    parser.add_argument("--moving-surface", action="store_true")
    parser.add_argument("--oriented-mark", action="store_true")
    parser.add_argument("--chroma-field", choices=("direct", "learned", "neural"))
    parser.add_argument("--relief", action="store_true")
    cuts = parser.add_mutually_exclusive_group()
    cuts.add_argument("--radial-cut", action="store_true")
    cuts.add_argument(
        "--cut-extent",
        action="store_const",
        const="selected",
        dest="radial_cut",
        help="Select the radial cut outline using simulated validation edits",
    )
    parser.add_argument("--dark-fraction", choices=("direct", "learned"))
    parser.add_argument("--wire-profile", choices=("direct", "neural", "fused"))
    parser.add_argument(
        "--link-edit",
        action="store_true",
        help="Refine support size warnings using learned attachment margins",
    )
    parser.add_argument("--part-detail", choices=("aligned", "coarse", "joint"))
    parser.add_argument("--aligned-support", action="store_true")
    parser.add_argument("--expansion", action="store_true")
    parser.add_argument("--span-residual", action="store_true")
    parser.add_argument("--span-texture", action="store_true")
    parser.add_argument("--edges", action="store_true")
    parser.add_argument("--color-extent", action="store_true")
    parser.add_argument("--color-reach", action="store_true")
    parser.add_argument("--pair-review", action="store_true")
    parser.add_argument("--short-extra", action="store_true")
    parser.add_argument("--opening-review", action="store_true")
    parser.add_argument("--surface-loss", action="store_true")
    parser.add_argument("--turn-review", action="store_true")
    parser.add_argument("--redirect", action="store_true")
    parser.add_argument("--occlusion", action="store_true")
    parser.add_argument("--surplus-type", action="store_true")
    parser.add_argument("--deficit-review", action="store_true")
    parser.add_argument("--accessible-area", choices=("direct", "learned"))
    parser.add_argument("--color-choice", action="store_true")
    parser.add_argument("--aperture", action="store_true")
    parser.add_argument("--paired-boundary", action="store_true")
    parser.add_argument("--arc-texture", action="store_true")
    parser.add_argument("--dim-span", action="store_true")
    parser.add_argument("--dim-mask", action="store_true")
    parser.add_argument("--smooth-span", choices=("direct", "learned"))
    parser.add_argument("--rim-color", choices=("direct", "learned"))
    parser.add_argument("--faint-opening", choices=("direct", "learned", "anchored"))
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    records = {root.name: [] for root in args.roots}
    if args.counts_dir and len(records) != len(args.roots):
        parser.error("Product directory names must be distinct when saving counts")
    if args.counts_dir:
        for product in records:
            output = args.counts_dir / f"{product}.csv"
            if output.exists():
                parser.error(f"Counts already exist at {output}")
    for seed in (42, 7):
        groups = [
            check(
                root,
                seed,
                records=records[root.name] if args.counts_dir else None,
                exchange=args.exchange,
                local=args.local,
                partial=args.partial,
                unseen=args.unseen,
                axis=args.axis,
                axis_paths=args.axis_paths,
                fragment=args.fragment,
                extra_shape=args.extra_shape,
                break_check=args.break_check,
                site_completion=args.site_completion,
                color_fringe=args.color_fringe,
                surface_patch=args.surface_patch,
                recolored=args.recolored,
                unassigned=args.unassigned,
                interior=args.interior,
                bare_ends=args.bare_ends,
                end_profile=args.end_profile,
                tip_rank=args.tip_rank,
                patch_memory=args.patch_memory,
                outline_core=args.outline_core,
                ragged_edge=args.ragged_edge,
                wave_mode=args.wave_mode,
                arc_gap=args.arc_gap,
                arc_search=args.arc_search,
                arc_review=args.arc_review,
                radial_scale=args.radial_scale,
                outline=args.outline,
                edges=args.edges,
                color_extent=args.color_extent,
                color_reach=args.color_reach,
                pair_review=args.pair_review,
                short_extra=args.short_extra,
                opening_review=args.opening_review,
                surface_loss=args.surface_loss,
                turn_review=args.turn_review,
                redirect=args.redirect,
                occlusion=args.occlusion,
                surplus_type=args.surplus_type,
                deficit_review=args.deficit_review,
                accessible_area=args.accessible_area,
                color_choice=args.color_choice,
                aperture=args.aperture,
                paired_boundary=args.paired_boundary,
                arc_texture=args.arc_texture,
                dim_span=args.dim_span,
                dim_mask=args.dim_mask,
                smooth_span=args.smooth_span,
                rim_color=args.rim_color,
                span_texture=args.span_texture,
                span_residual=args.span_residual,
                span_path=args.span_path,
                aligned_support=args.aligned_support,
                part_detail=args.part_detail,
                span_detail=args.span_detail,
                contact=args.contact,
                moving_surface=args.moving_surface,
                oriented_mark=args.oriented_mark,
                dark_fraction=args.dark_fraction,
                chroma_field=args.chroma_field,
                relief=args.relief,
                radial_cut=args.radial_cut,
                wire_profile=args.wire_profile,
                link_edit=args.link_edit,
                expansion=args.expansion,
                contrast=args.contrast,
                spread=args.spread,
                scuff=args.scuff,
                stroke=args.stroke,
                origin=args.origin,
                depletion=args.depletion,
                stable_range=args.stable_range,
                fine_change=args.fine_change,
                overlay=args.overlay,
                zone=args.zone,
                mix_range=args.mix_range,
                material_reconstruction=args.material_reconstruction,
                texture_loss=args.texture_loss,
                variant_spread=args.variant_spread,
                shine=args.shine,
                foreground=args.foreground,
                motion_interior=args.motion_interior,
                motion_context=args.motion_context,
                motion_frame=args.motion_frame,
                partner=args.partner,
                occupancy=args.occupancy,
                link_cells=args.link_cells,
                faint_opening=args.faint_opening,
            )
            for root in args.roots
        ]
        if all(groups):
            print(
                "all supplied collections",
                seed,
                metrics([row for rows in groups for row in rows]),
                flush=True,
            )
    if args.counts_dir:
        save_counts(args.counts_dir, records)
