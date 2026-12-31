"""Recount fresh composition masks against the same selection of historical stages."""

import argparse
import json
import lzma
from pathlib import Path

import cv2 as cv
import torch

from . import (
    exposed_material,
    length_alignment_results,
    length_completion_results,
    length_continuity_results,
    length_recovery_results,
    material_origin,
    material_outline_choice_results,
    material_transition_results,
    mobile_aperture_results,
    mobile_balance_results,
    mobile_chroma_results,
    mobile_clear_results,
    mobile_expand_results,
    mobile_reflect_results,
    mobile_ridge_results,
    mobile_rim_results,
    mobile_support_results,
    mobile_surround_results,
    patch_address_results,
    patch_conflict_results,
    path_gap,
    path_palette_results,
    pose_exchange_check,
    pose_shortfall_results,
    repeat_detail_results,
    row_partner_results,
    surface_agreement_results,
    surface_coherence_results,
    surface_indent_results,
    texture_dominance_results,
    texture_expectation_results,
    texture_occupancy_results,
    tint_contrast_results,
    variant_visibility_results,
)
from .live_inventory_check import compare, measure
from .live_review_check import expected as review_expected
from .live_scene import fit_scenes
from .mark_prediction_check import Rotated
from .material_regions_results import region_rows
from .mixture_shortage_results import read, replace
from .multi_vacancy_results import annotations
from .scene_extent_results import mixture_source
from .variant_detail_results import detail_rows


def historical(truth, seed):
    """Use the benchmark's joint material decision and all stages through print detail."""

    def source(annotations, start):
        regions = read("material_regions")[str(start)]
        mixtures = read("mixture_shortage")[str(start)]
        for product, items in region_rows(annotations, start, regions):
            yield product, replace(items, mixtures[product], 2)

    with lzma.open("normal_parts_variant_detail_results.json.xz") as f:
        records = json.load(f)[str(seed)]
    token = mixture_source.set(source)
    try:
        return dict(detail_rows(truth, seed, records))
    finally:
        mixture_source.reset(token)


def surface_rows(rows, seed):
    for name, module in (
        ("variant_visibility", variant_visibility_results),
        ("mobile_surround", mobile_surround_results),
        ("tint_contrast", tint_contrast_results),
    ):
        with lzma.open(f"normal_parts_{name}_results.json.xz") as f:
            records = json.load(f)[str(seed)]
        if records.keys() != rows.keys():
            raise ValueError("Unexpected surface collections")
        rows = {p: module.extend(items, records[p]) for p, items in rows.items()}
    return rows


def texture_rows(rows, seed):
    ridge = read("mobile_ridge")
    pitch = read("mobile_pitch")
    ends = read("mobile_ends")
    support = read("mobile_support")[str(seed)]
    if any(r.keys() != rows.keys() for r in (ridge, pitch, ends, support)):
        raise ValueError("Unexpected texture collections")
    result = {}
    for product, items in rows.items():
        for records in (ridge, pitch):
            items = mobile_ridge_results.extend(items, records[product])
        record = ends[product]
        selected = None if record is None else record[str(seed)]
        items = mobile_ridge_results.extend(items, selected)
        # Keep the more likely end, not the union of both possible ends.
        for _, masks in items.values():
            masks.pop()
        result[product] = mobile_support_results.extend(items, support[product])
    return result


def review_compact(before, after, radial, candidates):
    for key, (n, h, a) in candidates.items():
        total, history = before[key]
        if total != n or not 0 <= h <= min(n, a) or not 0 < a <= 640**2:
            raise ValueError("Invalid compact support counts")
        if history[-1][1] and radial["images"].get(key, [None])[0] == "normal":
            after[key][1][-1] = [h, a]


def radial_rows(rows, seed, *, compact=False):
    footprints = read("compact_support")[str(seed)] if compact else None
    if compact and footprints.keys() != rows.keys():
        raise ValueError("Unexpected compact collections")
    chroma = read("mobile_chroma")
    counts = read("mobile_counts")[str(seed)]
    balance = read("mobile_balance")
    coating = read("mobile_coating")
    rim = read("mobile_rim")
    faint = read("mobile_faint")
    novelty = read("mobile_novelty")
    archives = (chroma, counts, balance, coating, rim, faint, novelty)
    if any(r.keys() != rows.keys() for r in archives):
        raise ValueError("Unexpected radial collections")
    result = {}
    for product, items in rows.items():

        def select(records, product=product):
            row = records[product]
            return None if row is None else row[str(seed)]

        items = mobile_chroma_results.extend(items, chroma[product], seed)
        before = items
        items = mobile_balance_results.extend(items, select(balance), counts[product])
        if compact and footprints[product] and select(balance) is not None:
            review_compact(before, items, select(balance), footprints[product])
        items = mobile_chroma_results.extend(
            items, coating[product], seed, convex=False
        )
        items = mobile_rim_results.extend(items, select(rim))
        items = mobile_ridge_results.extend(items, faint[product])
        result[product] = mobile_ridge_results.extend(items, novelty[product])
    return result


def finish_rows(rows, seed):
    support = read("mobile_support")[str(seed)]
    expansion = read("mobile_expand")
    dominance = read("texture_dominance")
    clear = read("mobile_clear")
    aperture = read("mobile_aperture")
    reflect = read("mobile_reflect")
    if any(
        r.keys() != rows.keys()
        for r in (support, expansion, dominance, clear, aperture, reflect)
    ):
        raise ValueError("Unexpected outline collections")

    def select(row):
        return None if row is None else row[str(seed)]

    result = {}
    for product, items in rows.items():
        items = mobile_expand_results.extend(
            items, select(expansion[product]), support[product]
        )
        items = texture_dominance_results.extend(items, dominance[product])
        items = mobile_clear_results.extend(items, select(clear[product]))
        items = mobile_aperture_results.extend(items, aperture[product], seed)
        result[product] = mobile_reflect_results.extend(items, reflect[product])
    return result


def context_rows(rows, seed):
    colors = read("patch_address")
    textures = read("texture_expectation")
    conflicts = patch_conflict_results.load_records(
        Path("normal_parts_patch_conflict_results.jsonl")
    )
    partners = patch_conflict_results.load_records(
        Path("normal_parts_patch_conflict_extra.jsonl")
    )
    if any(r.keys() != rows.keys() for r in (colors, textures, conflicts, partners)):
        raise ValueError("Unexpected patch collections")
    result = {}
    for product, items in rows.items():
        items = patch_address_results.compare(items, colors[product])
        items = texture_expectation_results.compare(items, textures[product], seed)
        result[product] = patch_conflict_results.compare(
            items, conflicts[product], seed, partners[product]
        )
    return result


def relationship_rows(rows, seed):
    for name, module in (
        ("row_partner", row_partner_results),
        ("texture_occupancy", texture_occupancy_results),
        ("material_transition", material_transition_results),
    ):
        records = read(name)
        if records.keys() != rows.keys():
            raise ValueError("Unexpected relationship collections")
        rows = {p: module.compare(items, records[p], seed) for p, items in rows.items()}
    return rows


def review_rows(rows, seed):
    result = {}
    for product, records in rows.items():
        truth = {key: n for key, (n, _) in records.items()}
        proposals = review_expected(product, truth, seed)
        if proposals.keys() != records.keys():
            raise ValueError("Unexpected review photographs")
        result[product] = {
            key: (n, [masks[-1], masks[-1] if masks[-1][1] else proposals[key][1][-1]])
            for key, (n, masks) in records.items()
        }
    return result


def support_rows(rows, seed, *, mode="erase"):
    fill_only = mode in ("calibrated", "raw_relabel")
    shortened = mode in ("original", "aligned", "unchecked")
    if shortened:
        records = read("pose_shorter")
    elif fill_only:
        records = read("pose_relabel")
        mode = "raw" if mode == "raw_relabel" else mode
    else:
        records = read("pose_adaptive" if mode == "adaptive" else "pose_support")
    if records.keys() != rows.keys():
        raise ValueError("Unexpected support collections")
    result = {}
    for product, items in rows.items():
        updated = {k: (n, [m[-1], m[-1]]) for k, (n, m) in items.items()}
        record = records[product]
        candidates = {} if record is None else record[mode]
        if candidates and not shortened:
            candidates = candidates["images"]
        for key, pair in candidates.items():
            if key not in updated or pair.keys() != {"42", "7"}:
                raise ValueError("Unexpected support proposal")
            total, masks = updated[key]
            for n, h, a in pair.values():
                if (
                    any(type(x) is not int for x in (n, h, a))
                    or n != total
                    or not 0 <= h <= min(n, a)
                    or not 0 <= a <= 640**2
                ):
                    raise ValueError("Invalid support counts")
            _, h, a = pair[str(seed)]
            if shortened:
                prior = masks[0][1]
                if not (prior * 2 < a or prior > record["budget"]):
                    continue
            if a and (not fill_only or not masks[0][1]):
                masks[1] = [h, a]
        result[product] = updated
    return result


def surplus_rows(rows, seed, *, confirm=True, constant=False):
    records = read("pose_surplus")
    if records.keys() != rows.keys():
        raise ValueError("Unexpected surplus collections")
    result = {}
    for product, items in rows.items():
        updated = {k: (n, [m[-1], m[-1]]) for k, (n, m) in items.items()}
        for key, (confirmed, by_seed) in (records[product] or {}).items():
            if (
                key not in updated
                or type(confirmed) is not bool
                or by_seed.keys() != {"42", "7"}
            ):
                raise ValueError("Unexpected surplus proposal")
            total, masks = updated[key]
            for variants in by_seed.values():
                if len(variants) != 2:
                    raise ValueError("Missing surplus control")
                for n, h, a in variants:
                    if (
                        any(type(x) is not int for x in (n, h, a))
                        or n != total
                        or not 0 <= h <= min(n, a)
                        or not 0 <= a <= 640**2
                    ):
                        raise ValueError("Invalid surplus counts")
            _, h, a = by_seed[str(seed)][0 if constant else 1]
            if a and (confirmed or not confirm):
                masks[1] = [h, a]
        result[product] = updated
    return result


def overlay_rows(
    rows,
    *,
    breaks=None,
    interior=None,
    depth=None,
    origin=None,
    cores=None,
    learned_cores=None,
    seed=42,
):
    stages = [
        (name, mode)
        for name, mode in (
            ("material_breaks", breaks),
            ("interior_scales", interior),
            ("interior_depth", depth),
            ("material_origin", origin),
            ("surface_core", cores),
            ("surface_depth", learned_cores),
        )
        if mode is not None
    ]
    if len(stages) > 1:
        raise ValueError("Select one overlay stage at a time")
    source, mode = stages[0] if stages else ("surface_film", None)
    records = read(source)
    if origin is not None:
        records = records[str(seed)]
    if mode is not None:
        records = {
            name: None if value is None else value[mode]
            for name, value in records.items()
        }
    if records.keys() != rows.keys():
        raise ValueError("Unexpected overlay collections")
    result = {}
    for product, items in rows.items():
        updated = {k: (n, [m[-1], m[-1]]) for k, (n, m) in items.items()}
        for key, counts in (records[product] or {}).items():
            if (
                key not in updated
                or len(counts) != 3
                or any(type(i) is not int for i in counts)
            ):
                raise ValueError("Unexpected overlay candidate")
            n, hits, area = counts
            total, masks = updated[key]
            if n != total or not 0 <= hits <= min(n, area) or not 0 < area <= 640**2:
                raise ValueError("Invalid overlay counts")
            if (
                material_origin.expand(masks[0][1], area)
                if origin is not None
                else not masks[0][1]
            ):
                masks[1] = [hits, area]
        result[product] = updated
    return result


def exchange_rows(rows, seed, *, offsets=True, calibrated=False):
    source = "pose_confidence" if calibrated else "pose_offsets"
    records = read(source if offsets else "pose_exchange")
    if rows.keys() != records.keys():
        raise ValueError("Unexpected exchange collections")
    return {
        p: pose_exchange_check.compare(items, records[p], seed)
        for p, items in rows.items()
    }


def pose_rows(rows, seed):
    records = read("pose_shortfall")
    if rows.keys() != records.keys():
        raise ValueError("Unexpected pose collections")
    return {
        p: pose_shortfall_results.compare(items, records[p], seed)
        for p, items in rows.items()
    }


def material_outline_rows(rows, seed):
    original = read("material_patch")
    learned = read("material_outline_choice")
    if rows.keys() != original.keys() or rows.keys() != learned.keys():
        raise ValueError("Unexpected material outline collections")
    return {
        p: material_outline_choice_results.compare(items, original[p], learned[p], seed)
        for p, items in rows.items()
    }


def edge_rows(rows, seed):
    broad = read("surface_coherence")
    local = read("surface_chromatic")
    if rows.keys() != broad.keys() or rows.keys() != local.keys():
        raise ValueError("Unexpected edge collections")
    return {
        p: surface_coherence_results.compare(items, broad[p], local[p], seed)
        for p, items in rows.items()
    }


def palette_rows(rows, seed, report, previous=None):
    if rows.keys() != report.keys():
        raise ValueError("Unexpected outline collections")
    for product, record in report.items():
        if record is None:
            continue
        for key, (old, new) in record["changes"][str(seed)].items():
            total, masks = rows[product][key]
            # An earlier detector already claimed this image.
            prior = masks[0] if previous is None else previous[product][key][1][-1]
            if prior[1]:
                continue
            if old != [total, *masks[-1]] or new[0] != total:
                raise ValueError(f"{product}/{key}: surface outline mismatch")
            if not (
                0 < new[2] <= old[2]
                and 0 <= new[1] <= min(old[1], new[2])
                and old[1] - new[1] <= old[2] - new[2]
            ):
                raise ValueError("Invalid subset counts")
            rows[product][key] = total, [masks[-1], new[1:]]
    return rows


def shading_rows(rows, seed):
    names = ("indent_plain", "indent_results", "indent_partners", f"agreement_{seed}")
    stages = [
        json.loads(Path(f"normal_parts_surface_{name}.json").read_text())
        for name in names
    ]
    if any(record.keys() != rows.keys() for record in stages):
        raise ValueError("Unexpected shading collections")
    result = {}
    for product, items in rows.items():
        plain, indent, partners, agreement = (record[product] for record in stages)
        if (agreement is None) != (plain is None):
            raise ValueError("Inconsistent surface selection")
        earlier = surface_indent_results.compare(items, plain, indent, partners, seed)
        result[product] = surface_agreement_results.compare(earlier, agreement)
    return result


def landmark_rows(rows, seed):
    records = read("repeat_detail")
    if records.keys() != rows.keys():
        raise ValueError("Unexpected landmark collections")
    return {
        product: repeat_detail_results.compare(items, records[product], seed)
        for product, items in rows.items()
    }


def gap_rows(rows, seed, mode="learned"):
    records = read("path_gap")[str(seed)]
    if records.keys() != rows.keys():
        raise ValueError("Unexpected gap collections")
    result = {}
    for product, items in rows.items():
        updated = {k: (n, [m[-1], m[-1]]) for k, (n, m) in items.items()}
        record = records[product]
        if record is not None:
            for key, counts in record[mode].items():
                n, masks = updated[key]
                raw = record["raw"][key]
                for total, h, a in (raw, counts):
                    if total != n or not 0 <= h <= min(n, a) or not 0 < a <= 640**2:
                        raise ValueError("Invalid gap counts")
                if path_gap.replace(masks[0][1], raw[2]):
                    masks[1] = counts[1:]
        result[product] = updated
    return result


def path_rows(rows, seed):
    records = read("path_palette")
    if records.keys() != rows.keys():
        raise ValueError("Unexpected path collections")
    result = {}
    for product, items in rows.items():
        # The original comparison starts at the first column before tracing.
        base = {key: (n, [masks[-1]]) for key, (n, masks) in items.items()}
        result[product] = path_palette_results.compare(
            base, base, records[product], seed
        )
    return result


def length_rows(rows, seed):
    completed = read("length_completion")
    recovered = read("length_recovery")
    aligned = read("length_alignment")
    continuity = read("length_continuity")
    result = {}
    for product, records in rows.items():
        initial = length_completion_results.compare(records, completed[product], seed)
        # The first column is the unused earlier fragment control.
        restored = length_recovery_results.compare(
            initial, initial, recovered[product], seed
        )
        refined = length_alignment_results.compare(restored, aligned[product], seed)
        result[product] = length_continuity_results.compare(
            refined, continuity[product]
        )
    return result


def exposure_rows(rows, report):
    for name, record in report.items():
        if record is None:
            continue
        for key, (region, (total, hits, area)) in record["proposals"].items():
            n, masks = rows[name][key]
            if n != total:
                raise ValueError(f"{name}/{key}: darkening annotation mismatch")
            previous = masks[-1][1]
            if exposed_material.expand(previous, region) and exposed_material.expand(
                previous, area
            ):
                rows[name][key] = n, [masks[-1], [hits, area]]
    return rows


def footprint_rows(rows, report):
    """Only update archived warnings that match the original whole region."""
    for name, changes in report.items():
        if name not in rows:
            continue
        for key, (old, new) in changes.items():
            n, masks = rows[name][key]
            if n != old[0] or n != new[0]:
                raise ValueError(f"{name}/{key}: footprint annotation mismatch")
            if [n, *masks[-1]] == old:
                rows[name][key] = n, [masks[-1], new[1:]]
    return rows


def intrusion_rows(rows, report):
    for name, record in report.items():
        if record is None:
            continue
        for key, (total, hits, area) in record["proposals"].items():
            n, masks = rows[name][key]
            if n != total:
                raise ValueError(f"{name}/{key}: span annotation mismatch")
            if not masks[-1][1]:
                rows[name][key] = n, [masks[-1], [hits, area]]
    return rows


def decoder_rows(rows, report):
    """Replay only vacancy masks that survived unchanged through later checks."""
    for name, record in report.items():
        for key, (old, new) in record["changes"].items():
            n, masks = rows[name][key]
            if old != [n, *masks[-1]] or new[0] != n:
                raise ValueError(f"{name}/{key}: vacancy history mismatch")
            rows[name][key] = n, [masks[-1], new[1:]]
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int, choices=(42, 7))
    parser.add_argument("roots", nargs="+", type=Path)
    parser.add_argument("--without-orientation", action="store_true")
    parser.add_argument(
        "--test-turns",
        type=int,
        choices=(0, 1, 2, 3),
        default=0,
        help="Turn held-out inputs and undo the turn before scoring",
    )
    parser.add_argument("--without-span-context", action="store_true")
    parser.add_argument("--without-exposure", action="store_true")
    parser.add_argument("--without-shade", action="store_true")
    parser.add_argument("--without-chroma", action="store_true")
    reflection = parser.add_mutually_exclusive_group()
    reflection.add_argument("--without-glints", action="store_true")
    reflection.add_argument(
        "--learned-glints", action="store_true", help="Use the earlier ring predictor"
    )
    reflection.add_argument(
        "--edge-glints", action="store_true", help="Use fixed edge exclusion"
    )
    parser.add_argument("--without-intrusions", action="store_true")
    parser.add_argument("--without-trace-extent", action="store_true")
    parser.add_argument("--without-attachments", action="store_true")
    parser.add_argument("--without-path-scratches", action="store_true")
    parser.add_argument("--without-insert-context", action="store_true")
    parser.add_argument("--without-material-inserts", action="store_true")
    parser.add_argument("--without-repeated-error", action="store_true")
    parser.add_argument("--without-mark-context", action="store_true")
    parser.add_argument("--without-material-marks", action="store_true")
    parser.add_argument("--without-mark-mining", action="store_true")
    parser.add_argument("--without-wide-marks", action="store_true")
    parser.add_argument("--without-mark-outlines", action="store_true")
    parser.add_argument("--without-mark-revisit", action="store_true")
    parser.add_argument("--without-mixture-footprints", action="store_true")
    parser.add_argument("--without-interior-confidence", action="store_true")
    parser.add_argument("--without-shared-coverage", action="store_true")
    parser.add_argument("--aligned-marks", action="store_true")
    parser.add_argument("--without-scratch-context", action="store_true")
    parser.add_argument("--without-decoder", action="store_true")
    parser.add_argument("--without-lengths", action="store_true")
    parser.add_argument("--without-surfaces", action="store_true")
    parser.add_argument("--without-texture", action="store_true")
    parser.add_argument("--without-compact", action="store_true")
    parser.add_argument("--without-radial", action="store_true")
    parser.add_argument("--without-outlines", action="store_true")
    parser.add_argument("--without-context", action="store_true")
    parser.add_argument("--without-relationships", action="store_true")
    parser.add_argument("--without-review", action="store_true")
    parser.add_argument("--without-gaps", action="store_true")
    parser.add_argument("--without-learned-path", action="store_true")
    parser.add_argument("--without-landmarks", action="store_true")
    parser.add_argument("--without-border-refinement", action="store_true")
    parser.add_argument("--without-shading", action="store_true")
    parser.add_argument("--without-edge-detail", action="store_true")
    parser.add_argument("--without-surface-palette", action="store_true")
    parser.add_argument("--without-material-outlines", action="store_true")
    parser.add_argument("--without-pose-counts", action="store_true")
    parser.add_argument("--without-exchanges", action="store_true")
    parser.add_argument("--without-offsets", action="store_true")
    parser.add_argument("--without-calibrated-exchange", action="store_true")
    parser.add_argument("--without-overlays", action="store_true")
    parser.add_argument("--without-breaks", action="store_true")
    parser.add_argument("--without-interiors", action="store_true")
    parser.add_argument("--without-learned-depth", action="store_true")
    parser.add_argument("--without-surplus", action="store_true")
    parser.add_argument("--without-support", action="store_true")
    parser.add_argument("--without-adaptive", action="store_true")
    parser.add_argument("--without-relabel", action="store_true")
    parser.add_argument("--without-shorter", action="store_true")
    parser.add_argument("--without-origin", action="store_true")
    parser.add_argument("--without-learned-cores", action="store_true")
    parser.add_argument("--without-cores", action="store_true")
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    glint_method = "contrast"
    if args.edge_glints:
        glint_method = False
    elif args.learned_glints:
        glint_method = True
    scenes = fit_scenes(
        args.roots,
        args.seed,
        orientation=not args.without_orientation,
        decoder=not args.without_decoder,
        intrusions=not args.without_intrusions,
        attachments=not args.without_attachments,
        path_scratches=not args.without_path_scratches,
        material_inserts=not args.without_material_inserts,
        material_marks=not args.without_material_marks,
        repeated_error=not args.without_repeated_error,
        mark_context=not args.without_mark_context,
        mark_mining=not args.without_mark_mining,
        wide_marks=not args.without_wide_marks,
        mark_outlines=not args.without_mark_outlines,
        revisit_marks=not args.without_mark_revisit,
        mixture_footprints=not args.without_mixture_footprints,
        shared_coverage=not args.without_shared_coverage,
        interior_confidence=not args.without_interior_confidence,
        aligned_marks=args.aligned_marks,
        scratch_context=not args.without_scratch_context,
        insert_context=not args.without_insert_context,
        trace_extent=not args.without_trace_extent,
        span_context=not args.without_span_context,
        glints=not args.without_glints,
        shade=not args.without_shade,
        exposure=not args.without_exposure,
        chroma=not args.without_chroma,
        learned_glints=glint_method,
        lengths=not args.without_lengths,
        surfaces=not args.without_surfaces,
        texture=not args.without_texture,
        radial=not args.without_radial,
        compact=not args.without_compact,
        outlines=not args.without_outlines,
        context=not args.without_context,
        relationships=not args.without_relationships,
        final_review=not args.without_review,
        learned_path=not args.without_learned_path,
        gaps=not args.without_gaps,
        landmarks=not args.without_landmarks,
        shading=not args.without_shading,
        border_refinement=not args.without_border_refinement,
        edge_detail=not args.without_edge_detail,
        surface_palette=not args.without_surface_palette,
        material_outlines=not args.without_material_outlines,
        pose_counts=not args.without_pose_counts,
        exchanges=not args.without_exchanges,
        offsets=not args.without_offsets,
        calibrated_exchange=not args.without_calibrated_exchange,
        overlays=not args.without_overlays,
        breaks=not args.without_breaks,
        interiors=not args.without_interiors,
        learned_depth=not args.without_learned_depth,
        surplus=not args.without_surplus,
        support=not args.without_support,
        adaptive=not args.without_adaptive,
        relabel=not args.without_relabel,
        shorter=not args.without_shorter,
        origin=not args.without_origin,
        cores=not args.without_cores,
        learned_cores=not args.without_learned_cores,
    )
    actual = {
        root.name: measure(
            root, Rotated(model, args.test_turns) if args.test_turns else model
        )
        for root, model in zip(args.roots, scenes, strict=True)
    }
    expected = historical(annotations(args.roots), args.seed)
    if not args.without_surfaces:
        expected = surface_rows(expected, args.seed)
    if not args.without_texture:
        expected = texture_rows(expected, args.seed)
    if not args.without_radial:
        expected = radial_rows(expected, args.seed, compact=not args.without_compact)
    if not args.without_outlines:
        expected = finish_rows(expected, args.seed)
    if not args.without_lengths:
        expected = length_rows(expected, args.seed)
    if not args.without_context:
        expected = context_rows(expected, args.seed)
    if not args.without_relationships:
        expected = relationship_rows(expected, args.seed)
    if not args.without_review:
        expected = review_rows(expected, args.seed)
    if not args.without_learned_path:
        if not args.without_gaps:
            expected = gap_rows(expected, args.seed)
        expected = path_rows(expected, args.seed)
    if not args.without_landmarks:
        expected = landmark_rows(expected, args.seed)
    if not args.without_shading:
        previous = expected
        expected = shading_rows(previous, args.seed)
        if not args.without_border_refinement:
            expected = palette_rows(
                expected, args.seed, read("surface_border"), previous
            )
    if not args.without_edge_detail:
        expected = edge_rows(expected, args.seed)
        if not args.without_surface_palette:
            expected = palette_rows(expected, args.seed, read("surface_palette"))
    if not args.without_material_outlines:
        expected = material_outline_rows(expected, args.seed)
    if not args.without_pose_counts:
        expected = pose_rows(expected, args.seed)
    if not args.without_exchanges:
        expected = exchange_rows(
            expected,
            args.seed,
            offsets=not args.without_offsets,
            calibrated=not args.without_calibrated_exchange,
        )
    if not args.without_surplus:
        if args.without_support:
            expected = surplus_rows(expected, args.seed)
        else:
            expected = support_rows(
                expected,
                args.seed,
                mode="erase" if args.without_adaptive else "adaptive",
            )
            if not (
                args.without_adaptive or args.without_relabel or args.without_exchanges
            ):
                expected = support_rows(expected, args.seed, mode="calibrated")
                if not args.without_shorter:
                    expected = support_rows(expected, args.seed, mode="aligned")
    if not args.without_overlays:
        expected = overlay_rows(expected)
    if not args.without_breaks:
        expected = overlay_rows(expected, breaks="local")
    if not args.without_interiors:
        if args.without_learned_depth:
            expected = overlay_rows(expected, interior="joint")
        else:
            expected = overlay_rows(expected, depth="paired")
            expected = overlay_rows(expected, depth="clean")
    if not args.without_origin:
        expected = overlay_rows(expected, origin="triple", seed=args.seed)
    if not args.without_cores:
        if args.without_learned_cores:
            expected = overlay_rows(expected, cores="bounded")
        else:
            expected = overlay_rows(expected, learned_cores="paired")
            expected = overlay_rows(expected, learned_cores="clean")
    if not args.without_decoder:
        expected = decoder_rows(expected, read("layout_decoder")[str(args.seed)])
    if not (args.without_intrusions or args.without_learned_path):
        expected = intrusion_rows(expected, read("span_intrusion")[str(args.seed)])
        if not args.without_span_context:
            expected = intrusion_rows(expected, read("span_context")[str(args.seed)])
    if not (
        args.without_glints or args.without_interiors or args.without_learned_depth
    ):
        glints = (
            read("surface_glint")
            if args.edge_glints
            else read(
                "reflection_context" if args.learned_glints else "reflection_contrast"
            )[str(args.seed)]
        )
        expected = intrusion_rows(expected, glints)
    if not args.without_shade:
        expected = intrusion_rows(expected, read("material_shade"))
        if not (
            args.without_exposure
            or args.without_interiors
            or args.without_learned_depth
        ):
            expected = exposure_rows(expected, read("exposed_material")[str(args.seed)])
    if not args.without_chroma:
        expected = intrusion_rows(expected, read("material_chroma"))
    if not (args.without_attachments or args.without_learned_path):
        expected = intrusion_rows(
            expected,
            read("attachment" if args.without_trace_extent else "attachment_trace")[
                str(args.seed)
            ],
        )
    if not (args.without_path_scratches or args.without_learned_path):
        expected = intrusion_rows(
            expected,
            read("path_scratch" if args.without_scratch_context else "scratch_context")[
                str(args.seed)
            ],
        )
    if not args.without_material_inserts:
        expected = intrusion_rows(
            expected,
            read(
                "material_insert" if args.without_insert_context else "insert_context"
            )[str(args.seed)],
        )
    if not args.without_material_marks:
        if args.aligned_marks:
            report = "material_marks"
        elif args.without_mark_mining:
            report = "mark_ranks"
        elif args.without_wide_marks:
            report = "mark_mining"
        elif args.without_mark_outlines:
            report = "wide_marks"
        elif args.without_mark_revisit:
            report = "mark_outline"
        else:
            report = "mark_revisit"
        expected = intrusion_rows(expected, read(report)[str(args.seed)])
    if not args.without_mixture_footprints:
        expected = footprint_rows(expected, read("mixture_footprint")[str(args.seed)])
        if not args.without_interior_confidence:
            expected = footprint_rows(
                expected, read("mixture_confidence")[str(args.seed)]
            )
        if not args.without_shared_coverage:
            expected = footprint_rows(
                expected, read("mixture_occupancy")[str(args.seed)]
            )
    if not args.without_repeated_error:
        expected = intrusion_rows(expected, read("mark_direction")[str(args.seed)])
        if not args.without_mark_context:
            expected = intrusion_rows(
                expected, read("mark_context_vote")[str(args.seed)]
            )
    print(json.dumps(compare(actual, expected, "composition"), allow_nan=False))
