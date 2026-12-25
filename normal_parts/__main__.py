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
from .partition import indices


def save_image(path, im):
    path.parent.mkdir(exist_ok=True, parents=True)
    if not cv.imwrite(str(path), im):
        raise OSError(path)


def image_metrics(hist, mask):
    if not mask.any():
        return {}
    # Some logical annotations cover the entire image. Pixel AUROC and
    # AUPRO need background pixels for their false positive rate.
    with np.errstate(invalid="ignore", divide="ignore"):
        result = metrics(hist)
    if mask.all():
        result.update(pixel_auroc=None, aupro_30=None)
    return result


def run(args, *, emit=None):
    write_image = emit if emit is not None else save_image
    torch.set_num_threads(2)
    cv.setNumThreads(1)
    root = args.root
    out = args.output
    out.mkdir(exist_ok=True, parents=True)
    normal = load_normals(root / "train/good")
    if getattr(args, "shared_inventory", False) or getattr(
        args, "shared_components", False
    ):
        from .shared_inventory import SharedInventory

        model = SharedInventory(
            normal,
            args.seed,
            components=getattr(args, "shared_components", False),
            patch_search=getattr(args, "patch_search", False),
        )
    elif args.transfer or args.composition:
        if args.composition:
            from .composition import fit
        else:
            from .transfer import fit

        if getattr(args, "straight_strip", False):
            model = fit(normal, args.seed, straight_strip=True)
            if not getattr(model, "straight_strip", False):
                raise ValueError("Straight-strip control requires a linked layout")
        else:
            model = fit(normal, args.seed)
    else:
        model = Detector.fit(normal, args.seed)
    if getattr(args, "no_relative", False):
        if not getattr(model, "relative", None):
            raise ValueError("No nested motion relation to disable on this layout")
        model.relative.clear()
    validation = load_normals(root / "validation/good")
    if getattr(args, "check_attachments", False):
        model.check_attachments = True
    if getattr(args, "learn_continuation", False):
        model.learn_continuation = True
    if getattr(args, "rank_frames", False):
        model.rank_frames = True
    if getattr(args, "learn_rings", False):
        model.learn_rings = True
    if getattr(args, "learn_stripes", False):
        model.learn_stripes = True
    if getattr(args, "learn_rims", False):
        model.learn_rims = True
    if getattr(args, "complete_ends", False):
        model.complete_ends = True
    if getattr(args, "check_spare", False):
        model.check_spare = True
    if getattr(args, "learn_displacement", False):
        model.learn_displacement = True
    if getattr(args, "profile_interface", False):
        model.profile_interface = True
    if getattr(args, "learn_interface", False):
        model.learn_interface = True
    if getattr(args, "learn_contrast_surface", False):
        model.learn_contrast_surface = True
    if getattr(args, "learn_bands", False):
        model.learn_bands = True
    if getattr(args, "learn_film", False):
        model.learn_film = True
    if getattr(args, "recover_film", False):
        if not getattr(args, "learn_film", False):
            raise ValueError("Film recovery requires film detection")
        model.recover_film = True
    if getattr(args, "learn_mixtures", False):
        model.learn_mixtures = True
    if getattr(args, "learn_traces", False):
        model.learn_traces = True
    if getattr(args, "learn_tails", False):
        model.learn_tails = True
    if getattr(args, "learn_zone_counts", False):
        model.learn_zone_counts = True
    if getattr(args, "learn_sections", False):
        model.learn_sections = True
    if getattr(args, "learn_registered_color", False):
        model.learn_registered_color = True
    if getattr(args, "learn_outline", False):
        model.learn_outline = True
    if getattr(args, "learn_direction", False):
        model.learn_direction = True
    if getattr(args, "region_evidence", False):
        model.learn_region_evidence = True
    if getattr(args, "learn_joins", False):
        model.learn_joins = True
    if getattr(args, "respect_surplus", False):
        model.respect_surplus = True
    if getattr(args, "predict_views", False):
        model.predict_views = True
        model.cross_fit_links = getattr(args, "cross_fit_links", False)
        model.learn_conflict_pixels = getattr(args, "conflict_pixels", False)
    if getattr(args, "predict_layout", False):
        model.predict_layout = True
    if getattr(args, "aligned_types", False):
        model.aligned_types = True
    if getattr(args, "positive_pairs_only", False):
        model.positive_pairs_only = True
    if getattr(args, "aligned_surplus", False):
        model.aligned_surplus = True
    if getattr(args, "no_surface_recheck", False):
        model.surface_recheck = False
    if getattr(args, "isolated_texture", False):
        model.isolated_texture = True
    if getattr(args, "local_evidence", False):
        model.check_local_evidence = True
    if getattr(args, "free_space", False):
        model.learn_free_space = True
        model.direct_free_space = args.free_space == "direct"
    if getattr(args, "patch_deformation", False):
        model.learn_deformation = True
    if getattr(args, "vacancy", False):
        model.learn_vacancy = True
        model.learn_pixel_owner = getattr(args, "pixel_owner", False)
    if getattr(args, "contact_occupancy", False):
        model.learn_contact_occupancy = True
        model.learn_contact_track = getattr(args, "contact_track", False)
    if getattr(args, "material_field", False):
        model.learn_material_field = True
    if getattr(args, "material_extent", False):
        model.learn_material_extent = True
        model.rank_material = getattr(args, "rank_material", False)
        model.learn_region_texture = getattr(args, "region_texture", False)
    model.calibrate(validation)
    motion_stage = getattr(args, "motion_stage", None)
    if motion_stage is not None:
        if model.method != "landmark_motion":
            raise ValueError("This control requires a learned moving component")
        detector = model.variant
        detector.resolve_variant = motion_stage == "context"
        for atlas in detector.atlases:
            atlas.footprint = None
            if motion_stage == "baseline":
                atlas.interior = None
    if getattr(args, "no_endpoint_refinement", False) or getattr(
        args, "no_endpoint_pose", False
    ):
        if model.joint is None or model.joint.endpoints is None:
            raise ValueError("This control requires a learned endpoint surface")
        model.joint.endpoints.gap_limit = None
    if getattr(args, "no_endpoint_pose", False):
        model.joint.endpoints.pose_limit = None
    if getattr(args, "no_endpoint_surface", False):
        if model.joint is None or model.joint.endpoints is None:
            raise ValueError("This control requires a learned endpoint surface")
        model.joint.endpoints = None
    if getattr(args, "no_zone_boundary", False):
        model.zone_boundary = None
    if getattr(args, "no_partner_completion", False):
        if model.joint is None or model.joint.layout is None:
            raise ValueError("Partner completion requires an attachment layout")
        model.joint.layout.completion = None
    if getattr(args, "no_component_damage", False):
        model.component_damage = None
    if getattr(args, "no_link_surface", False):
        model.link_surface = None
    if getattr(args, "no_completion_check", False):
        model.completion_check = None
    if getattr(args, "no_mobile_material", False):
        model.mobile_material = None
    if getattr(args, "no_zone_reach", False):
        model.zone_reach = None
    if getattr(args, "no_zone_chip", False):
        model.zone_chip = None
    if getattr(args, "no_zone_direction", False):
        model.zone_direction = model.zone_reach = None
    if getattr(args, "no_zone_attachment", False):
        model.zone_attachment = None
    if getattr(args, "no_zone_break", False):
        model.zone_break = None
    if getattr(args, "no_zone_extent", False):
        if model.zone_extent is None:
            raise ValueError("This control requires a learned insertion extent model")
        model.zone_extent = None
    if getattr(args, "no_zone_identity", False):
        if model.zone_identity is None:
            raise ValueError("This control requires a learned insertion model")
        model.zone_identity = None
    if getattr(args, "no_stationary", False):
        if model.stationary is None:
            raise ValueError("This control requires a learned stationary model")
        model.stationary = None
    if getattr(args, "no_zone_mark", False):
        if model.zone_refinement is None or model.zone_refinement.mark is None:
            raise ValueError("This control requires a learned local mark model")
        model.zone_refinement.mark = None
    if getattr(args, "no_zone_refinement", False):
        if model.zone_refinement is None:
            raise ValueError("This control requires a learned zone refinement model")
        model.zone_refinement = None
    if getattr(args, "no_zone_fragment", False):
        if model.zone_fragment is None:
            raise ValueError("This control requires a learned fragment model")
        model.zone_break = model.zone_fragment = None
    if getattr(args, "no_zone_extension", False):
        if model.zone_extension is None:
            raise ValueError("This control requires a learned extension model")
        model.zone_extension = model.zone_direction = model.zone_reach = None
    if getattr(args, "no_zone_contrast", False):
        if model.zone_contrast is None:
            raise ValueError("This control requires a learned contrast model")
        model.zone_contrast = model.zone_extension = model.zone_fragment = None
        model.zone_boundary = model.zone_chip = model.completion_check = None
        model.zone_direction = model.zone_reach = None
    if getattr(args, "no_zone_silhouette", False):
        if model.zone_silhouette is None:
            raise ValueError("This control requires a learned silhouette model")
        model.zone_silhouette = None
    if getattr(args, "no_zone_context", False):
        if model.zone_context is None:
            raise ValueError("This control requires a learned zone context model")
        model.zone_context = None
    if getattr(args, "no_zone_completion", False):
        if model.zone_completion is None:
            raise ValueError("This control requires a learned zone template")
        model.zone_completion = model.zone_extension = model.zone_fragment = None
        model.zone_boundary = model.zone_chip = model.completion_check = None
        model.zone_direction = model.zone_reach = None
    if (
        getattr(args, "no_attachment_end", False)
        or getattr(args, "no_paired_extent", False)
        or getattr(args, "no_paired_profiles", False)
    ):
        model.attachment_end = None
        model.periodic = None
    if any(
        getattr(args, flag, False)
        for flag in ("no_paired_reflection", "no_paired_extent", "no_paired_profiles")
    ):
        model.reflection = None
    if getattr(args, "no_color_evidence", False):
        model.color_evidence = None
    if getattr(args, "no_mobile_boundary", False):
        model.boundary = None
    if getattr(args, "no_mobile_excess", False):
        model.excess = None
    if getattr(args, "no_mobile_wave", False):
        model.wave = None
    if getattr(args, "no_mobile_transplant", False):
        model.transplant = None
    if getattr(args, "no_mobile_sector", False):
        model.sector = None
    if (
        getattr(args, "unconditional_profile_fallback", False)
        and model.pair is not None
    ):
        model.pair.accept_normal = False
    if getattr(args, "no_periodic_attachment", False):
        model.periodic = None
    if getattr(args, "no_paired_extent", False) or getattr(
        args, "no_extent_axis", False
    ):
        if model.pair is None or model.pair.extent is None:
            raise ValueError("This control requires learned paired extents")
        if getattr(args, "no_paired_extent", False):
            model.pair.extent = None
        else:
            model.pair.correct_axis = False
    if getattr(args, "strict_mobile_labels", False):
        if model.mobile is None or not model.mobile.checked:
            raise ValueError("This control requires checked mobile counts")
        model.mobile.shortage_consensus = False
        model.mobile.completion = None
    if getattr(args, "no_mobile_profile", False):
        if model.surface is None or model.surface.profile is None:
            raise ValueError("This control requires a learned mobile profile model")
        model.surface.profile = None
    if getattr(args, "no_mobile_finish", False):
        if model.surface is None or model.surface.finish is None:
            raise ValueError("This control requires a learned mobile finish model")
        model.surface.finish = None
    if getattr(args, "recover_pair", False):
        model.recover_pair = True
    if getattr(args, "no_patch_break", False):
        model.patch_break = None
    if getattr(args, "no_scale_views", False) and model.surface is not None:
        model.surface.check_scale_views = False
    if getattr(args, "no_mobile_scale", False):
        if model.surface is None or model.surface.scale is None:
            raise ValueError("This control requires a learned mobile scale model")
        model.surface.scale = None
    if getattr(args, "no_mobile_texture", False):
        if model.surface is None or model.surface.texture is None:
            raise ValueError("This control requires a learned mobile texture model")
        model.surface.texture = None
    if (
        getattr(args, "no_type_completion", False)
        and getattr(model, "mobile", None) is not None
    ):
        model.mobile.completion = None
        model.mobile.midpoint_control = getattr(args, "count_midpoint", False)
    if getattr(args, "no_surplus_recovery", False):
        if getattr(model, "surplus_views", None) is None:
            raise ValueError("This control requires a learned surplus detector")
        model.surplus_views.recovery = False
    if getattr(args, "no_surplus_views", False):
        if not getattr(args, "shared_components", False):
            raise ValueError("Surplus views require --shared-components")
        model.surplus_views = None
    if getattr(args, "no_gap_surface", False):
        if not getattr(args, "shared_components", False):
            raise ValueError("Gap surface requires --shared-components")
        model.gap_surfaces = ()
    if getattr(args, "no_edge_repair", False):
        if not getattr(args, "shared_components", False):
            raise ValueError("Edge repair requires --shared-components")
        model.edge_repair = None
    if getattr(args, "no_mobile_networks", False):
        if model.surface is None:
            raise ValueError("This control requires a learned mobile surface model")
        model.neural_surface = False
    if getattr(args, "no_shape_support", False) and model.joint is not None:
        model.joint.shape = None
    if getattr(args, "no_continuity", False) and model.joint is not None:
        model.joint.continuity = None
    if getattr(args, "no_paired_profiles", False):
        model.pair = None
    support = getattr(args, "landmark_support", False)
    absence = getattr(args, "learned_absence", False) or support
    if absence and hasattr(model, "learn_absence"):
        model.follow_support = support
        model.learn_absence(normal, validation, args.seed)
    if hasattr(model, "boxes"):
        overview = np.uint8(np.mean(normal, 0))
        for x, y, w, h in model.boxes:
            cv.rectangle(overview, (x, y), (x + w, y + h), (0, 255, 255), 2)
        write_image(out / "regions.png", overview)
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
        write_image(out / "regions.png", overview)
        write_image(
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
    if getattr(args, "shared_inventory", False) or getattr(
        args, "shared_components", False
    ):
        info["inventory_method"] = model.method
        if getattr(args, "predict_views", False):
            info["view_prediction"] = model.view_prediction
            if getattr(args, "cross_fit_links", False):
                info["cross_fit_links"] = True
            if model.learn_conflict_pixels:
                info["conflict_pixels"] = (
                    {str(j): net.size for j, net in model.conflict_pixels.links.items()}
                    if model.conflict_pixels is not None else {}
                )
        if getattr(model, "check_attachments", False):
            info["check_attachments"] = True
        if getattr(model, "learn_continuation", False):
            info["continuation"] = model.continuation_report
        if getattr(model, "rank_frames", False):
            info["frame_rank"] = {
                str(j): motion.ranker.samples
                for j, motion in getattr(model.variant, "relative", {}).items()
                if motion.ranker is not None
            }
        if getattr(model, "learn_rings", False):
            info["rings"] = [s.report() for s in model.rings]
        if getattr(model, "learn_stripes", False):
            info["stripes"] = [s.report() for s in model.stripes]
        if getattr(model, "learn_rims", False):
            info["rims"] = [s.report() for s in model.rims]
        if getattr(model, "complete_ends", False):
            info["end_completion"] = getattr(getattr(model.zone_chip, "completion", None), "samples", 0)
        if getattr(model, "check_spare", False):
            info["spare_component"] = vars(model.spare_component) if model.spare_component else None
        if getattr(model, "learn_displacement", False):
            info["displacements"] = [s.report() for s in model.interfaces]
        if getattr(model, "profile_interface", False):
            info["interface_profiles"] = [s.report() for s in model.interfaces]
        if getattr(model, "learn_interface", False):
            info["interfaces"] = [s.report() for s in model.interfaces]
        if getattr(model, "learn_contrast_surface", False):
            info["contrast_surface"] = [s.report() for s in model.contrast_surface]
        if getattr(model, "learn_bands", False):
            info["bands"] = [s.report() for s in model.bands]
        if getattr(model, "learn_film", False):
            info["film"] = [s.report() for s in model.film]
        if getattr(model, "recover_film", False):
            info["recovered_film"] = sum(s.foreground is not None for s in model.film)
        if getattr(model, "learn_mixtures", False):
            info["mixtures"] = [m.report() for m in model.mixtures]
        if getattr(model, "learn_traces", False):
            info["traces"] = [m.report() for m in model.traces]
        if getattr(model, "learn_tails", False):
            info["tails"] = [m.report() for m in model.tails]
        if getattr(model, "learn_zone_counts", False):
            info["zone_counts"] = model.zone_counts is not None
        if getattr(model, "learn_sections", False):
            info["sections"] = model.sections.describe() if model.sections else {}
        if getattr(model, "learn_registered_color", False):
            info["registered_color"] = model.registered_color.report() if model.registered_color else []
        if getattr(model, "learn_outline", False):
            info["outline"] = model.outline_limit
        if getattr(model, "learn_direction", False):
            info["learn_direction"] = True
            if model.direction is not None:
                info["direction"] = {
                    "training_pairs": model.direction.training_pairs,
                    "floor": model.direction.floor,
                }
        if getattr(model, "learn_region_evidence", False):
            info["region_evidence"] = True
            if model.region_evidence is not None:
                info["region_limit"] = model.region_evidence.limit
        if getattr(model, "learn_joins", False):
            info["learn_joins"] = True
            join = getattr(model.joint, "join", None)
            if join is not None:
                info["join"] = {
                    "width": model.joint.density,
                    "profile_limit": join.profile_limit,
                    "field_limit": join.field_limit,
                }
        if getattr(model,"respect_surplus",False):
            info["respect_surplus"] = True
        if getattr(model, "layout_prediction", None) is not None:
            info["layout_prediction"] = model.layout_prediction
        if getattr(args, "free_space", False):
            space = model.free_space
            info["free_space"] = (
                None
                if space is None
                else {
                    "direct": model.direct_free_space,
                    "edge_threshold": space.threshold,
                    "closing_width": space.width,
                }
            )
        if getattr(args, "patch_search", False):
            info["patch_search"] = None
            if model.mobile is not None:
                search = model.mobile.search
                info["patch_search"] = {
                    "count": search.count,
                    "radius": search.outer,
                    "peaks_per_part": search.peaks_per_part,
                    "kernel_size": len(search.kernel),
                    "recover_pair": model.recover_pair,
                    "surface_recheck": model.surface_recheck,
                    "deformation_limit": model.patch_deformation.limit
                    if model.patch_deformation is not None
                    else None,
                    "local_references": model.local_evidence.references
                    if model.local_evidence is not None
                    else None,
                    "isolated_texture_limit": model.wave.free_limit
                    if model.wave is not None
                    else None,
                    "local_finish_limit": model.surface.local_finish_limit
                    if model.surface is not None
                    else None,
                    "aligned_types": model.mobile.aligned_types,
                    "aligned_surplus": model.mobile.registered_surplus is not None,
                    "break_limit": model.patch_break.limit
                    if model.patch_break is not None
                    else None,
                    "scale_views": bool(
                        model.surface and model.surface.check_scale_views
                    ),
                }
                if model.recover_pair and model.pair and model.pair.extent:
                    info["patch_search"]["validation_pairs"] = (
                        model.pair.extent.rank_control(validation, model.inventory)
                    )
        completion = getattr(getattr(model, "mobile", None), "completion", None)
        if completion is not None:
            info["type_completion"] = {
                "direct": completion.direct,
                "context": completion.accuracy,
                "majority": completion.baseline,
                "shuffled": completion.shuffled,
                "limit": completion.limit,
            }
        if model.surplus_views is not None:
            info["surplus_views"] = {
                "agreement": model.surplus_views.agreement,
                "recovery": model.surplus_views.recovery,
                "expected": model.surplus_views.expected.tolist(),
                "minimum_response": float(model.surplus_views.floor),
                "margin": model.surplus_views.limit,
            }
        if model.contact_occupancy is not None:
            info["contact_occupancy"] = model.contact_occupancy.validation
        if model.vacancy is not None:
            info["vacancy"] = {
                "roles": len(model.vacancy.masks),
                "threshold": model.vacancy.threshold,
                "limit": model.vacancy.limit,
                "pixel_owner": model.vacancy.owner is not None,
            }
        if model.rank_material:
            info["rank_material"] = True
        if model.region_textures:
            info["region_texture_limits"] = [t.limit for t in model.region_textures]
        if model.material_extents:
            info["material_extents"] = [
                extent.parameters() for extent in model.material_extents
            ]
        if model.material_field is not None:
            info["material_field"] = {
                "width": model.material_field.width,
                "limit": model.material_field.limit,
            }
        if model.gap_surfaces:
            info["gap_surfaces"] = [
                {"brightness": float(m.light), "limit": m.limit}
                for m in model.gap_surfaces
            ]
        if model.edge_repair is not None:
            info["edge_repair_limit"] = float(model.edge_repair.limit)
        if model.component_damage is not None:
            info["component_damage"] = {
                "limit": model.component_damage.limit,
                "width": float(model.component_damage.width),
                "tolerance": float(model.component_damage.tolerance),
            }
        if model.joint is not None:
            if model.joint.layout is not None:
                info["attachment_layout"] = {
                    "subdivisions": model.joint.layout.counts.tolist(),
                    "validation_agreement": model.joint.layout.agreement,
                }
                completion = model.joint.layout.completion
                if completion is not None:
                    info["partner_completion"] = {
                        "selected": completion.selected.tolist(),
                        "validation_rmse": completion.error.tolist(),
                        "baseline_rmse": completion.baseline.tolist(),
                    }
                path_model = model.joint.layout.path
                if path_model is not None:
                    info["attachment_layout"]["spread"] = path_model.spread.tolist()
                    if path_model.window is not None:
                        info["attachment_layout"]["window"] = path_model.window.tolist()
            info["joint_views"] = {
                "agreement": model.joint.agreement,
                "heights": model.joint.heights.tolist(),
                "gap_limit": float(model.joint.gap_limit),
                "position_limit": float(model.joint.limit),
                "pose_correction": bool(model.joint.weights.any()),
            }
        if getattr(model, "sector", None) is not None:
            info["mobile_sector"] = {
                k: v for k, v in vars(model.sector).items() if k != "net"
            }
        if getattr(model, "periodic", None) is not None:
            info["periodic_attachment"] = {
                "ceiling": model.periodic.ceiling,
                "invert": model.patch_search and not model.positive_pairs_only,
                "limit": model.periodic.limit,
                "agreement": model.periodic.agreement,
            }
        if getattr(model, "attachment_end", None) is not None:
            info["attachment_end"] = vars(model.attachment_end)
        if model.pair is not None:
            info["paired_profiles"] = {
                "contrast_box": model.pair.box,
                "accept_normal": model.pair.accept_normal,
                "validation_agreement": model.pair.agreement,
                "independent_agreement": model.pair.shuffled,
            }
    if absence:
        info["learned_absence"] = getattr(
            model, "support", None
        ) is not None and hasattr(model, "learn_absence")
    if support:
        info["landmark_support"] = info["learned_absence"]
    if getattr(args, "no_relative", False):
        info["relative_motion"] = False
    if getattr(model, "straight_strip", False):
        info["straight_strip"] = True
    print(json.dumps(info), flush=True)
    if args.image:
        im = read(args.image)
        scores, events = model.predict(im, relations=not args.no_relations)
        encoded = np.rint(scores * 255).astype("uint8")
        write_image(out / "score.png", encoded)
        write_image(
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
        paths = sorted((root / "test" / group).glob("*.png"))
        for index in indices(len(paths), args.portion):
            path = paths[index]
            score, events = model.predict(read(path), relations=not args.no_relations)
            score = np.rint(score * 255).astype("uint8")
            write_image(out / "maps" / group / path.name, score)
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
                **image_metrics(hist, mask),
            }
        groups[group] = np.stack(rows)
    info.update(
        split=args.portion,
        results=summarize(groups),
        check=summarize({k: v[np.arange(len(v)) % 4 != 0] for k, v in groups.items()}),
        per_image=details,
    )
    if args.composition and args.portion == "all":
        info["partitions"] = {
            portion: summarize(
                {k: v[indices(len(v), portion)] for k, v in groups.items()}
            )
            for portion in ("development", "reserved")
        }
    print(json.dumps(info["results"], indent=2))
    if emit is None:
        (out / "report.json").write_text(json.dumps(info, indent=2, allow_nan=False))
    return info


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--image", type=Path)
    parser.add_argument("--no-relations", action="store_true")
    parser.add_argument(
        "--no-relative",
        action="store_true",
        help="Disable only the nested motion check for a paired comparison",
    )
    parser.add_argument(
        "--portion", choices=["all", "development", "reserved"], default="all"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--transfer", action="store_true")
    mode.add_argument("--composition", action="store_true")
    mode.add_argument(
        "--shared-components",
        action="store_true",
        help="Learn landmark inventories and motion-conditioned variant models",
    )
    parser.add_argument(
        "--patch-search",
        action="store_true",
        help="Discover mobile components using recurring image patches",
    )
    parser.add_argument(
        "--no-type-completion",
        action="store_true",
        help="Use explicit type counts instead of masked patch prediction",
    )
    parser.add_argument(
        "--count-midpoint",
        action="store_true",
        help="Keep the neural detector's spare-peak gate with explicit counts",
    )
    surplus = parser.add_mutually_exclusive_group()
    surplus.add_argument(
        "--no-surplus-recovery",
        action="store_true",
        help="Evaluate surplus detection with strong landmark proposals only",
    )
    surplus.add_argument(
        "--no-surplus-views",
        action="store_true",
        help="Disable the surplus check on aligned landmark views",
    )
    parser.add_argument(
        "--no-gap-surface",
        action="store_true",
        help="Disable the exposed surface check between nested objects",
    )
    parser.add_argument(
        "--no-edge-repair",
        action="store_true",
        help="Disable the quiet-surface edge check in the shared component detector",
    )
    mode.add_argument(
        "--shared-inventory",
        action="store_true",
        help="Evaluate learned landmark inventories alone, without the structural detector",
    )
    parser.add_argument(
        "--straight-strip",
        action="store_true",
        help="Use a straight path for the linked-layout segmentation control",
    )
    parser.add_argument(
        "--learned-absence",
        action="store_true",
        help="Learn the missing-part regions independently on repeated layouts",
    )
    parser.add_argument(
        "--landmark-support",
        action="store_true",
        help="Follow learned regions and recover repeated surpluses on repeated layouts",
    )
    parser.add_argument(
        "--no-paired-profiles",
        action="store_true",
        help="Disable the learned appearance-pair alarm after normal calibration",
    )
    parser.add_argument(
        "--no-continuity",
        action="store_true",
        help="Disable only the learned interruption detector on paired landmarks",
    )
    parser.add_argument(
        "--no-shape-support",
        action="store_true",
        help="Disable the grayscale occupancy check for apparent gaps",
    )
    parser.add_argument(
        "--no-color-evidence",
        action="store_true",
        help="Disable the shared neural color refinement for small surface alerts",
    )
    parser.add_argument(
        "--no-mobile-boundary",
        action="store_true",
        help="Disable learned rough texture refinement of boundary gaps",
    )
    parser.add_argument(
        "--no-mobile-excess",
        action="store_true",
        help="Disable learned extent and familiarity checks on surplus parts",
    )
    parser.add_argument(
        "--no-mobile-wave",
        action="store_true",
        help="Disable the faint periodic texture detector",
    )
    parser.add_argument(
        "--no-mobile-transplant",
        action="store_true",
        help="Disable the low-contrast insertion network",
    )
    parser.add_argument(
        "--no-mobile-sector",
        action="store_true",
        help="Disable erased-sector prediction on mobile components",
    )
    parser.add_argument(
        "--unconditional-profile-fallback",
        action="store_true",
        help="Allow paired appearance alarms even after a normal length measurement",
    )
    parser.add_argument(
        "--no-periodic-attachment",
        action="store_true",
        help="Disable completion of low-contrast periodic parts",
    )
    parser.add_argument(
        "--no-paired-reflection",
        action="store_true",
        help="Disable the learned reflection check on paired components",
    )
    parser.add_argument(
        "--no-attachment-end",
        action="store_true",
        help="Disable recovery of missing landmarks from learned attachment texture",
    )
    parser.add_argument(
        "--no-paired-extent",
        action="store_true",
        help="Disable learned endpoint lengths while retaining paired profiles",
    )
    parser.add_argument(
        "--no-extent-axis",
        action="store_true",
        help="Project learned lengths without refitting the centerline",
    )
    parser.add_argument(
        "--strict-mobile-labels",
        action="store_true",
        help="Require agreement on every individual identity under center shifts",
    )
    parser.add_argument(
        "--no-mobile-profile",
        action="store_true",
        help="Disable learned surface profile detection",
    )
    parser.add_argument(
        "--no-mobile-finish",
        action="store_true",
        help="Disable textured surface refinement",
    )
    parser.add_argument(
        "--pixel-owner",
        action="store_true",
        help="Learn vacancy boundaries from normal landmark sets",
    )
    parser.add_argument(
        "--vacancy",
        action="store_true",
        help="Assign underfilled pixels to a missing landmark using visible components",
    )
    parser.add_argument(
        "--contact-track",
        action="store_true",
        help="Estimate the displaced material near an empty attachment",
    )
    parser.add_argument(
        "--contact-occupancy",
        action="store_true",
        help="Check if the expected attachment is visible inside a learned region",
    )
    parser.add_argument(
        "--rank-material",
        action="store_true",
        help="Retain continuous network evidence in refined material maps",
    )
    parser.add_argument(
        "--region-texture",
        action="store_true",
        help="Refine material alerts using texture learned from region interiors",
    )
    parser.add_argument(
        "--material-extent",
        action="store_true",
        help="Learn normal material coverage and detect spills and contraction",
    )
    parser.add_argument(
        "--material-field",
        action="store_true",
        help="Check color and texture inside learned regions without stable centers",
    )
    free_space = parser.add_mutually_exclusive_group()
    free_space.add_argument(
        "--free-space",
        action="store_const",
        const="bounded",
        help="Learn occupied material and refine the movement boundary for mobile shortages",
    )
    free_space.add_argument(
        "--direct-free-space",
        dest="free_space",
        action="store_const",
        const="direct",
        help="Predict the entire mobile shortage mask from the two learned fields",
    )
    parser.add_argument(
        "--patch-deformation",
        action="store_true",
        help="Learn to locate synthetic bends in registered component patches",
    )
    parser.add_argument(
        "--local-evidence",
        action="store_true",
        help="Compare local alerts with normal responses for the predicted type",
    )
    parser.add_argument(
        "--isolated-texture",
        action="store_true",
        help="Calibrate dim texture away from detected parts on normal images",
    )
    parser.add_argument(
        "--no-surface-recheck",
        action="store_true",
        help="Skip the second assessment of local damage and boundary alerts",
    )
    parser.add_argument(
        "--positive-pairs-only",
        action="store_true",
        help="Disable random contrast reversal in periodic attachment training",
    )
    parser.add_argument(
        "--aligned-surplus",
        action="store_true",
        help="Estimate surplus masks with learned type templates and no radial classifier",
    )
    parser.add_argument(
        "--aligned-types",
        action="store_true",
        help="Learn missing type relationships from registered patch intensities",
    )
    parser.add_argument(
        "--recover-pair",
        action="store_true",
        help="Check weak spare landmarks against learned pair lengths before alerting",
    )
    parser.add_argument(
        "--no-patch-break",
        action="store_true",
        help="Disable the aligned missing-material predictor on silent images",
    )
    parser.add_argument(
        "--no-scale-views",
        action="store_true",
        help="Disable multiview scale and spare-center checks on patch detections",
    )
    parser.add_argument(
        "--no-mobile-scale",
        action="store_true",
        help="Disable multiscale compact component refinement",
    )
    parser.add_argument(
        "--no-mobile-texture",
        action="store_true",
        help="Disable learned mobile texture support after calibration",
    )
    parser.add_argument(
        "--no-mobile-networks",
        action="store_true",
        help="Disable mobile damage networks after calibration, preserving statistical checks",
    )
    parser.add_argument(
        "--no-zone-boundary",
        action="store_true",
        help="Disable the learned zone limits on reconstructed fragments",
    )
    parser.add_argument(
        "--no-partner-completion",
        action="store_true",
        help="Disable context-based localization of an absent partner",
    )
    parser.add_argument(
        "--no-component-damage",
        action="store_true",
        help="Disable the aligned component damage detector",
    )
    parser.add_argument(
        "--no-link-surface",
        action="store_true",
        help="Disable the learned surface check between paired landmarks",
    )
    parser.add_argument(
        "--no-completion-check",
        action="store_true",
        help="Disable the material and surface check for thin template residuals",
    )
    parser.add_argument(
        "--no-mobile-material",
        action="store_true",
        help="Disable material verification for broad mobile scene alerts",
    )
    parser.add_argument(
        "--no-zone-reach",
        action="store_true",
        help="Disable the directed check for sustained gaps in faint material",
    )
    parser.add_argument(
        "--no-zone-chip",
        action="store_true",
        help="Disable the learned check for narrowing at component ends",
    )
    parser.add_argument(
        "--no-zone-direction",
        action="store_true",
        help="Disable the learned orientation check for faint extensions",
    )
    parser.add_argument(
        "--no-zone-attachment",
        action="store_true",
        help="Disable learned attachments on inserted components",
    )
    parser.add_argument(
        "--no-zone-break",
        action="store_true",
        help="Disable learned break direction and missing pixel refinement",
    )
    parser.add_argument(
        "--no-zone-extent",
        action="store_true",
        help="Disable learned extent recovery for incomplete damage alerts",
    )
    parser.add_argument(
        "--no-zone-identity",
        action="store_true",
        help="Disable learned insertion selection and extra-component boundary recovery",
    )
    parser.add_argument(
        "--no-stationary",
        action="store_true",
        help="Disable learned stationary structure detection",
    )
    parser.add_argument(
        "--no-zone-mark",
        action="store_true",
        help="Disable the local color-change network",
    )
    parser.add_argument(
        "--no-zone-refinement",
        action="store_true",
        help="Disable learned refinement of zone damage and detail masks",
    )
    parser.add_argument(
        "--no-zone-fragment",
        action="store_true",
        help="Disable learned fragment classification and reconstruction",
    )
    parser.add_argument(
        "--no-zone-extension",
        action="store_true",
        help="Disable the aligned extension network after calibration",
    )
    parser.add_argument(
        "--no-zone-contrast",
        action="store_true",
        help="Disable alignment by learned color contrast",
    )
    parser.add_argument(
        "--no-zone-silhouette",
        action="store_true",
        help="Disable silhouette completion after calibration",
    )
    parser.add_argument(
        "--no-zone-context",
        action="store_true",
        help="Disable full-zone context refinement after calibration",
    )
    parser.add_argument(
        "--no-zone-completion",
        action="store_true",
        help="Disable shape completion while retaining neural surface predictions",
    )
    parser.add_argument(
        "--no-endpoint-surface",
        action="store_true",
        help="Disable the endpoint appearance model after calibration",
    )
    parser.add_argument(
        "--no-endpoint-pose",
        action="store_true",
        help="Keep endpoint appearance only, disabling attachment and surplus checks",
    )
    parser.add_argument(
        "--no-endpoint-refinement",
        action="store_true",
        help="Disable the split and oversized-region checks on segmented endpoints",
    )
    parser.add_argument(
        "--motion-stage",
        choices=("baseline", "interior", "context"),
        help="Evaluate a moving-component control before frame rotation",
    )
    parser.add_argument(
        "--conflict-pixels", action="store_true",
        help="Localize confirmed disagreements in component and image coordinates",
    )
    parser.add_argument(
        "--predict-views", action="store_true",
        help="Choose the fixed-region detector by predicting masked context",
    )
    parser.add_argument(
        "--predict-layout", action="store_true",
        help="Choose the spatial model by normal landmark deletion error",
    )
    parser.add_argument(
        "--respect-surplus", action="store_true",
        help="Keep a surplus when a damage alarm is spatially unrelated",
    )
    parser.add_argument(
        "--learn-joins", action="store_true",
        help="Learn overlapping ends and fragments between paired landmarks",
    )
    parser.add_argument(
        "--region-evidence", action="store_true",
        help="Learn whole-region evidence for weak color changes",
    )
    parser.add_argument(
        "--learn-direction", action="store_true",
        help="Rank attachment directions from intact normal pairs",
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
    if args.cross_fit_links and not args.predict_views:
        parser.error("--cross-fit-links requires --predict-views")
    if args.check_attachments and not args.shared_components:
        parser.error("--check-attachments requires --shared-components")
    if args.learn_continuation and not args.shared_components:
        parser.error("--learn-continuation requires --shared-components")
    if args.rank_frames and not args.shared_components:
        parser.error("--rank-frames requires --shared-components")
    if args.learn_rings and not args.shared_components:
        parser.error("--learn-rings requires --shared-components")
    if args.learn_stripes and not args.shared_components:
        parser.error("--learn-stripes requires --shared-components")
    if args.learn_rims and not args.shared_components:
        parser.error("--learn-rims requires --shared-components")
    if args.complete_ends and not args.shared_components:
        parser.error("--complete-ends requires --shared-components")
    if args.check_spare and not args.shared_components:
        parser.error("--check-spare requires --shared-components")
    if args.learn_displacement and not args.shared_components:
        parser.error("--learn-displacement requires --shared-components")
    if args.profile_interface and not args.shared_components:
        parser.error("--profile-interface requires --shared-components")
    if args.learn_interface and not args.shared_components:
        parser.error("--learn-interface requires --shared-components")
    if args.learn_contrast_surface and not args.shared_components:
        parser.error("--learn-contrast-surface requires --shared-components")
    if args.learn_bands and not args.shared_components:
        parser.error("--learn-bands requires --shared-components")
    if args.learn_film and not args.shared_components:
        parser.error("--learn-film requires --shared-components")
    if args.recover_film and not args.learn_film:
        parser.error("--recover-film requires --learn-film")
    if args.learn_mixtures and not args.shared_components:
        parser.error("--learn-mixtures requires --shared-components")
    if args.learn_traces and not args.shared_components:
        parser.error("--learn-traces requires --shared-components")
    if args.learn_tails and not args.shared_components:
        parser.error("--learn-tails requires --shared-components")
    if args.learn_zone_counts and not args.shared_components:
        parser.error("--learn-zone-counts requires --shared-components")
    if args.learn_sections and not args.shared_components:
        parser.error("--learn-sections requires --shared-components")
    if args.learn_registered_color and not args.shared_components:
        parser.error("--learn-registered-color requires --shared-components")
    if args.learn_outline and not args.free_space:
        parser.error("--learn-outline requires --free-space")
    if args.learn_direction and not args.shared_components:
        parser.error("--learn-direction requires --shared-components")
    if args.region_evidence and not args.shared_components:
        parser.error("--region-evidence requires --shared-components")
    if args.learn_joins and not args.shared_components:
        parser.error("--learn-joins requires --shared-components")
    if args.respect_surplus and not args.shared_components:
        parser.error("--respect-surplus requires --shared-components")
    if args.conflict_pixels and not args.predict_views:
        parser.error("--conflict-pixels requires --predict-views")
    if args.predict_views and not args.shared_components:
        parser.error("--predict-views requires --shared-components")
    if args.predict_layout and not args.shared_components:
        parser.error("--predict-layout requires --shared-components")
    if args.motion_stage and not args.shared_components:
        parser.error("--motion-stage requires --shared-components")
    if args.no_endpoint_refinement and (
        not args.shared_components or args.no_endpoint_surface
    ):
        parser.error(
            "--no-endpoint-refinement requires --shared-components and the endpoint surface"
        )
    if args.no_endpoint_pose and (
        not args.shared_components or args.no_endpoint_surface
    ):
        parser.error(
            "--no-endpoint-pose requires --shared-components and the endpoint surface"
        )
    if args.no_endpoint_surface and not args.shared_components:
        parser.error("--no-endpoint-surface requires --shared-components")
    if args.no_color_evidence and not args.shared_components:
        parser.error("--no-color-evidence requires --shared-components")
    if args.no_zone_boundary and not args.shared_components:
        parser.error("--no-zone-boundary requires --shared-components")
    if args.pixel_owner and not args.vacancy:
        parser.error("--pixel-owner requires --vacancy")
    if args.vacancy and not args.shared_components:
        parser.error("--vacancy requires --shared-components")
    if args.contact_track and not args.contact_occupancy:
        parser.error("--contact-track requires --contact-occupancy")
    if args.contact_occupancy and not args.shared_components:
        parser.error("--contact-occupancy requires --shared-components")
    if args.rank_material and not args.material_extent:
        parser.error("--rank-material requires --material-extent")
    if args.region_texture and not args.material_extent:
        parser.error("--region-texture requires --material-extent")
    if args.material_extent and not args.shared_components:
        parser.error("--material-extent requires --shared-components")
    if args.material_field and not args.shared_components:
        parser.error("--material-field requires --shared-components")
    if args.free_space and not args.shared_components:
        parser.error("Free-space prediction requires --shared-components")
    if args.patch_deformation and not args.patch_search:
        parser.error("--patch-deformation requires --patch-search")
    if args.local_evidence and not args.aligned_types:
        parser.error("--local-evidence requires --aligned-types")
    if args.isolated_texture and not args.patch_search:
        parser.error("--isolated-texture requires --patch-search")
    if args.no_surface_recheck and not args.patch_search:
        parser.error("--no-surface-recheck requires --patch-search")
    if args.positive_pairs_only and not args.patch_search:
        parser.error("--positive-pairs-only requires --patch-search")
    if args.aligned_surplus and (not args.aligned_types or args.no_mobile_excess):
        parser.error("--aligned-surplus requires --aligned-types and surplus checks")
    if args.aligned_types and (
        not args.patch_search or args.no_type_completion or args.strict_mobile_labels
    ):
        parser.error(
            "--aligned-types requires --patch-search and neural type completion"
        )
    if args.recover_pair and not args.patch_search:
        parser.error("--recover-pair requires --patch-search")
    if args.no_patch_break and not args.patch_search:
        parser.error("--no-patch-break requires --patch-search")
    if args.no_scale_views and not args.patch_search:
        parser.error("--no-scale-views requires --patch-search")
    if args.patch_search and not args.shared_components:
        parser.error("--patch-search requires --shared-components")
    if args.count_midpoint and not args.no_type_completion:
        parser.error("--count-midpoint requires --no-type-completion")
    if args.no_type_completion and not args.shared_components:
        parser.error("--no-type-completion requires --shared-components")
    if args.no_partner_completion and not args.shared_components:
        parser.error("--no-partner-completion requires --shared-components")
    if args.no_component_damage and not args.shared_components:
        parser.error("--no-component-damage requires --shared-components")
    if args.no_link_surface and not args.shared_components:
        parser.error("--no-link-surface requires --shared-components")
    if args.no_completion_check and not args.shared_components:
        parser.error("--no-completion-check requires --shared-components")
    if args.no_mobile_material and not args.shared_components:
        parser.error("--no-mobile-material requires --shared-components")
    if args.no_zone_reach and not args.shared_components:
        parser.error("--no-zone-reach requires --shared-components")
    if args.no_zone_chip and not args.shared_components:
        parser.error("--no-zone-chip requires --shared-components")
    if args.no_zone_direction and not args.shared_components:
        parser.error("--no-zone-direction requires --shared-components")
    if args.no_zone_attachment and not args.shared_components:
        parser.error("--no-zone-attachment requires --shared-components")
    if args.no_zone_break and not args.shared_components:
        parser.error("--no-zone-break requires --shared-components")
    if args.no_zone_extent and not args.shared_components:
        parser.error("--no-zone-extent requires --shared-components")
    if args.no_zone_identity and not args.shared_components:
        parser.error("--no-zone-identity requires --shared-components")
    if args.no_stationary and not args.shared_components:
        parser.error("--no-stationary requires --shared-components")
    if args.no_zone_mark and (not args.shared_components or args.no_zone_refinement):
        parser.error("--no-zone-mark requires --shared-components and zone refinement")
    if args.no_zone_refinement and not args.shared_components:
        parser.error("--no-zone-refinement requires --shared-components")
    if args.no_zone_fragment and (
        not args.shared_components or args.no_zone_completion or args.no_zone_contrast
    ):
        parser.error(
            "--no-zone-fragment requires --shared-components, zone completion and contrast"
        )
    if args.no_zone_extension and (
        not args.shared_components or args.no_zone_completion or args.no_zone_contrast
    ):
        parser.error(
            "--no-zone-extension requires --shared-components, zone completion and contrast"
        )
    if args.no_zone_contrast and (
        not args.shared_components or args.no_zone_completion
    ):
        parser.error(
            "--no-zone-contrast requires --shared-components and zone completion"
        )
    if args.no_zone_silhouette and not args.shared_components:
        parser.error("--no-zone-silhouette requires --shared-components")
    if args.no_zone_context and not args.shared_components:
        parser.error("--no-zone-context requires --shared-components")
    if args.no_zone_completion and not args.shared_components:
        parser.error("--no-zone-completion requires --shared-components")
    if (
        args.no_paired_reflection
        or args.no_paired_extent
        or args.no_extent_axis
        or args.no_attachment_end
        or args.no_periodic_attachment
    ) and not args.shared_components:
        parser.error("Paired extent controls require --shared-components")
    if (
        args.no_mobile_boundary
        or args.no_mobile_excess
        or args.no_mobile_wave
        or args.no_mobile_transplant
        or args.no_mobile_sector
        or args.unconditional_profile_fallback
    ) and not args.shared_components:
        parser.error("Mobile component controls require --shared-components")
    if args.no_paired_extent and args.no_extent_axis:
        parser.error("--no-extent-axis requires the paired extent model")
    if args.strict_mobile_labels and not args.shared_components:
        parser.error("--strict-mobile-labels requires --shared-components")
    if args.no_mobile_profile and (
        not args.shared_components or args.no_mobile_networks
    ):
        parser.error(
            "--no-mobile-profile requires --shared-components and mobile networks"
        )
    if args.no_mobile_finish and (
        not args.shared_components or args.no_mobile_networks
    ):
        parser.error(
            "--no-mobile-finish requires --shared-components and mobile networks"
        )
    if args.no_mobile_scale and (not args.shared_components or args.no_mobile_networks):
        parser.error(
            "--no-mobile-scale requires --shared-components and mobile networks"
        )
    if args.no_mobile_texture and (
        not args.shared_components or args.no_mobile_networks
    ):
        parser.error(
            "--no-mobile-texture requires --shared-components and mobile networks"
        )
    if (
        args.no_surplus_views or args.no_surplus_recovery
    ) and not args.shared_components:
        parser.error("Surplus view controls require --shared-components")
    if args.no_mobile_networks and not args.shared_components:
        parser.error("--no-mobile-networks requires --shared-components")
    if args.no_shape_support and not args.shared_components:
        parser.error("--no-shape-support requires --shared-components")
    if args.no_continuity and not args.shared_components:
        parser.error("--no-continuity requires --shared-components")
    if args.no_paired_profiles and not args.shared_inventory:
        parser.error("--no-paired-profiles requires --shared-inventory")
    if args.landmark_support and (not args.composition or args.learned_absence):
        parser.error(
            "--landmark-support requires --composition and excludes --learned-absence"
        )
    if args.learned_absence and not args.composition:
        parser.error("--learned-absence requires --composition")
    if args.straight_strip and not args.composition:
        parser.error("--straight-strip requires --composition")
    run(args)
