"""Use learned mobile edits where healthy discovery qualifies and pattern scores elsewhere."""

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from . import site_pattern_mass as mass
from .site_distant_swap_dice import summarize
from .site_set_edit_check import check as compact
from .site_swap_inventory_check import load
from .site_swap_repair import folds

METHODS = (
    "count",
    "matched",
    "shuffled",
    "learned_count",
    "all",
    "points",
    "shape",
    "photo",
    "rotated",
)


SPAN_METHODS = (
    "shape",
    "rule",
    ("local", 0.25),
    ("context", 0.25),
    ("context", 0.35),
    ("context", 0.5),
)


def route(base, proposals, mobile, area, hit, *, methods=METHODS):
    if mobile is None:
        movement, extra = proposals
        _, mask = mass.combine(base, extra[-1], movement)
        values = np.stack([(mask * area).sum(1), hit.sum(1), (mask * hit).sum(1)], 1)
        return np.repeat(values[:, None], len(methods), axis=1)
    groups = []
    for key in methods:
        rows = np.asarray(mobile[key])
        counts = rows[(rows[:, 0] + rows[:, 1]) > 0, 2:]
        if not np.array_equal(counts[:, 1], hit.sum(1)):
            raise ValueError("Inconsistent test order or reference pixel counts")
        groups.append(counts)
    return np.stack(groups, 1)


def reference_counts(root):
    """Independently recount masks without training an unused fallback."""
    from localization_metrics import load_mask

    from .data import read

    paths = sorted(root.glob("test/*/*.png"))
    shape = read(paths[0]).shape[:2]
    rows = []
    for path in paths:
        group = path.parent.name
        good = group == "good"
        area = 0 if good else int(load_mask(root, group, path, shape).sum())
        rows.append((good, group == "logical_anomalies", area))
    return np.asarray(rows, dtype=np.int64)


def verified(rows, reference):
    counts = np.asarray(rows, dtype=np.int64)
    if not np.array_equal(counts[:, [0, 1, 3]], reference):
        raise ValueError("Inconsistent class, test order or reference pixel counts")
    p, a, t = counts[:, 2:].T
    if np.any((t < 0) | (t > p) | (t > a)):
        raise ValueError("Impossible pixel overlap")
    return counts[:, 2:]


def breakdown(rows):
    """Report each defect family with the same healthy photos in its denominator."""
    good, logical, p, a, t = np.asarray(rows, dtype=np.int64).T
    values = {}
    for group, select in (
        ("logical", good + logical > 0),
        ("structural", logical == 0),
        ("combined", np.ones(len(good), bool)),
    ):
        bad = select & (good == 0)
        if not bad.any():
            continue
        values[group] = {
            "pooled": round(float(200 * t[select].sum() / (p + a)[select].sum()), 3),
            "mean": round(float(np.mean(200 * t[bad] / (p + a)[bad])), 3),
            "misses": int((t[bad] == 0).sum()),
            "extra_pixels": int((p - t)[select].sum()),
            "missing_pixels": int((a - t)[select].sum()),
        }
    return values


def report_covered(mobile, methods):
    reference = {root: reference_counts(root) for root in mobile}
    print(methods)
    for seed in (42, 7):
        counts = []
        for root, results in mobile.items():
            counts.append(
                np.stack(
                    [verified(results[seed][key], reference[root]) for key in methods],
                    1,
                )
            )
            print(
                seed,
                root,
                methods[-1],
                breakdown(results[seed][methods[-1]]),
                flush=True,
            )
        good, logical, _ = np.concatenate(list(reference.values())).T
        for group, select in (
            ("logical", good + logical > 0),
            ("structural", logical == 0),
            ("combined", np.ones(len(good), bool)),
        ):
            print(
                seed,
                group,
                *[
                    x.round(3).tolist()
                    for x in summarize(np.concatenate(counts)[select])
                ],
                flush=True,
            )


def report(repairs, proposals, truth, mobile, *, methods=METHODS):
    print(methods)
    for i, seed in enumerate((42, 7)):
        rows = []
        for name, (v, t) in repairs.items():
            base = t[-2 + i] > v[-2 + i].max()
            rows.append(
                route(
                    base,
                    proposals[name][i],
                    mobile[name].get(seed),
                    *truth[name],
                    methods=methods,
                )
            )
        print(
            seed,
            *[x.round(3).tolist() for x in summarize(np.concatenate(rows))],
            flush=True,
        )


LINK_METHODS = ("base", "color", "both", "bounded")


def link_routes(mobile, links):
    # A reliable mobile inventory keeps priority over paired discovery.
    result = links.copy()
    for seed, rows in mobile.items():
        chosen = rows.get(("context", 0.25), rows["shape"])
        result[seed] = dict.fromkeys(LINK_METHODS, chosen)
    return result


def check(
    roots,
    *,
    spans=False,
    links=False,
    transfer=False,
    cells=False,
    motion=False,
    damage=False,
    repair=False,
    pairs=False,
    palette=False,
    paired_damage=False,
    cell_damage=False,
    relative_patch=False,
    material_spread=False,
    patch_palette=False,
    joint_residue=False,
    available_space=False,
    span_confirmation=False,
    opening=False,
    local_vote=False,
    stable_texture=False,
    layout_vote=False,
    repeated_surface=False,
    color_review=False,
    residue_review=False,
    end_surface=False,
    free_ends=False,
    smooth_insert=False,
    single_surface=False,
    contour_inventory=False,
    color_support=False,
    radial_review=False,
    sector_completion=False,
    insert_boundary=False,
    tip_context=False,
    boundary_support=False,
    item_surface=False,
    item_injury=False,
    peak_context=False,
    transition=False,
    material_presence=False,
    direction_review=False,
    missing_surface=False,
    surface_mark=False,
    joint_completion=False,
    exchange_extent=False,
    divider_context=False,
    cell_outline=False,
    exposed_region=False,
    frame_choice=False,
    surplus_vote=False,
    gap_reflection=False,
    item_density=False,
    density_review=False,
):
    item_density = item_density or density_review
    gap_reflection = gap_reflection or item_density
    surplus_vote = surplus_vote or gap_reflection
    frame_choice = frame_choice or surplus_vote
    exposed_region = exposed_region or frame_choice
    cell_outline = cell_outline or exposed_region
    divider_context = divider_context or cell_outline
    exchange_extent = exchange_extent or divider_context
    joint_completion = joint_completion or exchange_extent
    surface_mark = surface_mark or joint_completion
    missing_surface = missing_surface or surface_mark
    direction_review = direction_review or missing_surface
    material_presence = material_presence or direction_review
    transition = transition or material_presence
    peak_context = peak_context or transition
    item_injury = item_injury or peak_context
    item_surface = item_surface or item_injury
    boundary_support = boundary_support or item_surface
    tip_context = tip_context or boundary_support
    insert_boundary = insert_boundary or tip_context
    sector_completion = sector_completion or insert_boundary
    radial_review = radial_review or sector_completion
    color_support = color_support or radial_review
    contour_inventory = contour_inventory or color_support
    single_surface = single_surface or contour_inventory
    smooth_insert = smooth_insert or single_surface
    free_ends = free_ends or smooth_insert
    end_surface = end_surface or free_ends
    residue_review = residue_review or end_surface
    color_review = color_review or residue_review
    repeated_surface = repeated_surface or color_review
    layout_vote = layout_vote or repeated_surface
    stable_texture = stable_texture or layout_vote
    local_vote = local_vote or stable_texture
    opening = opening or local_vote
    span_confirmation = span_confirmation or opening
    available_space = available_space or span_confirmation
    origins, palettes = {}, {}
    joint_residue = joint_residue or available_space
    patch_palette = patch_palette or joint_residue
    material_spread = material_spread or patch_palette
    relative_patch = relative_patch or material_spread
    cell_damage = cell_damage or relative_patch
    paired_damage = paired_damage or cell_damage
    palette = palette or paired_damage
    pairs = pairs or palette
    repair = repair or pairs
    damage = damage or repair
    motion = motion or damage
    cells = cells or motion
    transfer = transfer or cells
    links = links or transfer
    sources = {} if transfer else None
    spans = spans or links
    methods = LINK_METHODS if links else SPAN_METHODS if spans else METHODS
    if len(roots) != 5 or len({p.resolve() for p in roots}) != 5:
        raise ValueError("Supply five distinct collections")
    products, truth, proposals, mobile = {}, {}, {}, {}
    alternatives_by_root = {}
    bridges = {root: {} for root in roots}
    inventories = {root: {} for root in roots}
    for root in roots:
        alternatives_by_root[root] = {}
        mobile[root] = compact(
            root,
            spans=spans,
            sources=sources,
            damage=alternatives_by_root[root] if damage else None,
            **({"inventory": inventories[root]} if joint_residue else {}),
        )
        if span_confirmation:
            origins[root] = {
                seed: (mobile[root][seed]["shape"], mobile[root][seed]["context", 0.25])
                for seed in inventories[root]
            }
        if spans:
            for rows in mobile[root].values():
                if "rule" not in rows:
                    rows.update(dict.fromkeys(SPAN_METHODS, rows["shape"]))
        if links:
            from .site_link_edit_check import check as paired

            alternatives = {}
            if len(mobile[root]) < 2:
                alternatives = (
                    paired(root, bridges=bridges[root])
                    if paired_damage
                    else paired(root)
                )
                for seed in mobile[root]:
                    bridges[root].pop(seed, None)
            mobile[root] = link_routes(mobile[root], alternatives)
    if transfer:
        from .site_edit_transfer_check import METHODS as transfer_methods
        from .site_edit_transfer_check import extend

        methods = transfer_methods
        mixtures = {root: {} for root in roots}
        targets = {root: {} for root in roots}
        regional = {root: {} for root in roots}
        mobile = {
            root: extend(
                root,
                rows,
                sources,
                repairs=regional[root],
                targets=targets[root] if pairs else None,
                **({"mixtures": mixtures[root]} if relative_patch else {}),
            )
            if repair
            else extend(root, rows, sources)
            for root, rows in mobile.items()
        }
    if cells:
        from . import site_stable_cells_check as stable

        methods = stable.METHODS
        layouts = {root: {} for root in roots}
        mobile = {
            root: stable.extend(root, rows, layouts=layouts[root])
            if cell_damage
            else stable.extend(root, rows)
            for root, rows in mobile.items()
        }
    if motion:
        from . import site_motion_swap_check as moving

        methods = moving.METHODS
        reviews = {root: {} for root in roots}
        mobile = {
            root: moving.extend(root, rows, reviews=reviews[root])
            if frame_choice
            else moving.extend(root, rows)
            for root, rows in mobile.items()
        }
    if damage:
        from . import site_candidate_damage as local

        methods = local.METHODS
        mobile = {
            root: local.extend(rows, alternatives_by_root[root])
            for root, rows in mobile.items()
        }
    if repair:
        from . import site_material_repair as material

        methods = material.METHODS
        mobile = {
            root: material.extend(rows, regional[root]) for root, rows in mobile.items()
        }
    if pairs:
        from . import site_pair_transfer as exchange

        methods = exchange.METHODS
        mobile = {
            root: exchange.extend(root, roots, rows, targets[root])
            for root, rows in mobile.items()
        }
    if palette:
        from . import site_palette_transfer as color

        methods = color.METHODS
        mobile = color.extend(mobile)
    if paired_damage:
        from . import site_pair_damage as surface

        methods = surface.METHODS
        mobile = {
            root: surface.extend(root, rows, bridges[root])
            for root, rows in mobile.items()
        }
    if cell_damage:
        from . import site_cell_damage as local_cells

        methods = local_cells.METHODS
        mobile = {
            root: local_cells.extend(root, rows, layouts[root])
            for root, rows in mobile.items()
        }
    if relative_patch:
        from . import site_relative_patch as patches

        methods = patches.METHODS
        mobile = {
            root: patches.extend(root, rows, mixtures[root])
            for root, rows in mobile.items()
        }
    if material_spread:
        from . import site_material_spread as spread

        methods = spread.METHODS
        mobile = {
            root: spread.extend(root, rows, targets[root], mixtures[root])
            for root, rows in mobile.items()
        }
    if free_ends:
        initial = mobile
    if patch_palette:
        from . import site_patch_palette as patch_colors

        methods = patch_colors.METHODS
        mobile = (
            patch_colors.extend(mobile, capture=palettes)
            if span_confirmation
            else patch_colors.extend(mobile)
        )
    if joint_residue:
        from . import site_joint_residue as residue

        methods = residue.METHODS
        spaces = {root: {} for root in roots}
        captures = {root: {} for root in roots}
        mobile = {
            root: residue.extend(
                root,
                rows,
                inventories[root],
                available=spaces[root],
                **({"capture": captures[root]} if residue_review else {}),
            )
            if available_space
            else residue.extend(root, rows, inventories[root])
            for root, rows in mobile.items()
        }
    if available_space:
        from . import site_available_space as available

        methods = available.METHODS
        mobile = {
            root: available.extend(rows, spaces[root]) for root, rows in mobile.items()
        }
    if span_confirmation:
        from . import site_span_confirmation as confirm

        methods = confirm.METHODS
        mobile = {
            root: confirm.extend(
                root, rows, inventories[root], origins[root], palettes[root]
            )
            for root, rows in mobile.items()
        }
    if opening:
        from . import site_opening as surface

        methods = surface.METHODS
        opening_models = {root: {} for root in mobile}
        mobile = {
            root: surface.extend(root, rows, capture=opening_models[root])
            if boundary_support
            else surface.extend(root, rows)
            for root, rows in mobile.items()
        }
    if local_vote:
        from . import site_local_vote as vote

        methods = vote.METHODS
        mobile = {
            root: vote.extend(root, rows, mixtures[root])
            for root, rows in mobile.items()
        }
    if stable_texture:
        from . import site_stable_texture as texture

        methods = texture.METHODS
        mobile = {
            root: texture.extend(root, rows, targets[root], mixtures[root])
            for root, rows in mobile.items()
        }
    if layout_vote:
        from . import site_layout_vote as layout

        methods = layout.METHODS
        mobile = {
            root: layout.extend(root, rows, mixtures[root])
            for root, rows in mobile.items()
        }
    if repeated_surface:
        from . import site_repeated_surface as surface_review

        methods = surface_review.METHODS
        pitch_models = {root: {} for root in roots}
        mobile = {
            root: surface_review.extend(
                root,
                rows,
                inventories[root],
                **({"capture": pitch_models[root]} if single_surface else {}),
            )
            for root, rows in mobile.items()
        }
    if color_review:
        from . import site_color_review as colors

        methods = colors.METHODS
        mobile = {
            root: colors.extend(root, rows, inventories[root], palettes[root])
            for root, rows in mobile.items()
        }
    if residue_review:
        from . import site_residue_review as review

        methods = review.METHODS
        mobile = {
            root: review.extend(root, rows, inventories[root], captures[root])
            for root, rows in mobile.items()
        }
    if end_surface:
        from . import site_end_surface as ends

        methods = ends.METHODS
        mobile = {
            root: ends.extend(root, rows, inventories[root], palettes[root])
            for root, rows in mobile.items()
        }
    if free_ends:
        from . import site_free_ends as exposed

        methods = exposed.METHODS
        mobile = {
            root: exposed.extend(root, rows, inventories[root], initial[root])
            for root, rows in mobile.items()
        }
    if smooth_insert:
        from . import site_smooth_insert as smooth

        methods = smooth.METHODS
        mobile = {root: smooth.extend(root, rows) for root, rows in mobile.items()}
    if single_surface:
        from . import site_single_surface as single

        methods = single.METHODS
        mobile = {
            root: single.extend(root, rows, pitch_models[root])
            for root, rows in mobile.items()
        }
    if contour_inventory:
        from . import site_contour_inventory as contour

        methods = contour.METHODS
        mobile = {
            root: contour.extend(
                root, rows, inventories[root], origins[root], captures[root]
            )
            for root, rows in mobile.items()
        }
    if color_support:
        from . import site_color_support as support

        methods = support.METHODS
        mobile = {
            root: support.extend(
                root, rows, inventories[root], captures[root], palettes[root]
            )
            for root, rows in mobile.items()
        }
    if radial_review:
        from . import site_radial_review as radial

        methods = radial.METHODS
        mobile = {
            root: radial.extend(
                root, rows, inventories[root], origins[root], captures[root]
            )
            for root, rows in mobile.items()
        }
    if sector_completion:
        from . import site_sector_completion as sectors

        methods = sectors.METHODS
        mobile = {
            root: sectors.extend(root, rows, inventories[root], captures[root])
            for root, rows in mobile.items()
        }
    if insert_boundary:
        from . import site_insert_boundary as boundary

        methods = boundary.METHODS
        mobile = {
            root: boundary.extend(root, rows, inventories[root], captures[root])
            for root, rows in mobile.items()
        }
    if tip_context:
        from . import site_tip_context as tips

        methods = tips.METHODS
        mobile = {
            root: tips.extend(
                root, rows, inventories[root], captures[root], pitch_models[root]
            )
            for root, rows in mobile.items()
        }
    if boundary_support:
        from . import site_boundary_support as support

        methods = support.METHODS
        mobile = {
            root: support.extend(root, rows, opening_models[root])
            for root, rows in mobile.items()
        }
    if item_surface:
        from . import site_item_surface as items

        methods = items.METHODS
        mobile = {
            root: items.extend(root, rows, mixtures[root])
            for root, rows in mobile.items()
        }
    if item_injury:
        from . import site_item_injury as injuries

        methods = injuries.METHODS
        injury_models = {root: {} for root in mobile}
        mobile = {
            root: injuries.extend(
                root, rows, mixtures[root], capture=injury_models[root]
            )
            if peak_context
            else injuries.extend(root, rows, mixtures[root])
            for root, rows in mobile.items()
        }
    if peak_context:
        from . import site_peak_context as context

        methods = context.METHODS
        mobile = {
            root: context.extend(root, rows, mixtures[root], injury_models[root])
            for root, rows in mobile.items()
        }
    if transition:
        from . import site_transition as transitions

        methods = transitions.METHODS
        mobile = transitions.extend(mobile)
    if material_presence:
        from . import site_material_presence as presence

        methods = presence.METHODS
        mobile = {root: presence.extend(root, rows) for root, rows in mobile.items()}
    if direction_review:
        from . import site_direction_review as directions

        methods = directions.METHODS
        mobile = {
            root: directions.extend(root, rows, inventories[root])
            for root, rows in mobile.items()
        }
    if missing_surface:
        from . import site_missing_surface as surface

        methods = surface.METHODS
        mobile = {root: surface.extend(root, rows) for root, rows in mobile.items()}
    if surface_mark:
        from . import site_surface_mark as marks

        methods = marks.METHODS
        mobile = marks.extend(mobile)
    if joint_completion:
        from . import site_joint_completion as completion

        methods = completion.METHODS
        mobile = {
            root: completion.extend(root, rows, inventories[root])
            for root, rows in mobile.items()
        }
    if exchange_extent:
        from . import site_exchange_extent as exchange

        prepared = {root: {} for root in roots}

        methods = exchange.METHODS
        mobile = {
            root: exchange.extend(
                root,
                rows,
                inventories[root],
                origins[root],
                **({"prepared": prepared[root]} if surplus_vote else {}),
            )
            for root, rows in mobile.items()
        }
    if divider_context:
        from . import site_divider_context as dividers

        methods = dividers.METHODS
        mobile = {
            root: dividers.extend(root, rows, layouts[root])
            for root, rows in mobile.items()
        }
    if cell_outline:
        from . import site_cell_outline as outlines

        methods = outlines.METHODS
        mobile = {
            root: outlines.extend(root, rows, layouts[root])
            for root, rows in mobile.items()
        }
    if exposed_region:
        from . import site_exposed_region as exposure

        methods = exposure.METHODS
        mobile = {
            root: exposure.extend(root, rows, targets[root], mixtures[root])
            for root, rows in mobile.items()
        }
    if frame_choice:
        from . import site_frame_choice as frames

        methods = frames.METHODS
        mobile = {
            root: frames.extend(rows, reviews[root]) for root, rows in mobile.items()
        }
    if surplus_vote:
        from . import site_surplus_vote as vote

        methods = vote.METHODS
        mobile = {
            root: vote.extend(root, rows, prepared[root], origins[root])
            for root, rows in mobile.items()
        }
    if gap_reflection:
        from . import site_gap_reflection as reflection

        methods = reflection.METHODS
        mobile = {
            root: reflection.extend(root, rows, mixtures[root])
            for root, rows in mobile.items()
        }
    if item_density:
        from . import site_item_density as density

        methods = density.METHODS
        mobile = {
            root: density.extend(root, rows, mixtures[root])
            for root, rows in mobile.items()
        }
    if density_review:
        from . import site_density_review as review

        methods = review.METHODS
        mobile = {root: review.extend(root, rows) for root, rows in mobile.items()}
    if motion and all({42, 7}.issubset(rows) for rows in mobile.values()):
        return report_covered(mobile, methods)
    for root in roots:
        products[root], truth[root] = load(root)
        proposals[root] = [None, None]
        if len(mobile[root]) < 2:
            group = mass.photos(root)
            for i, seed in enumerate((42, 7)):
                if seed not in mobile[root]:
                    proposals[root][i] = mass.proposals(group, seed)
    report(
        dict(folds(products, per_cell=True)),
        proposals,
        truth,
        mobile,
        methods=methods,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs=5, type=Path)
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    parser.add_argument("--spans", action="store_true")
    parser.add_argument(
        "--links",
        action="store_true",
        help="Include length edits and try paired supports when mobile discovery declines",
    )
    parser.add_argument(
        "--transfer",
        action="store_true",
        help="Try transferring mobile edit reasoning to regional inventories after paired discovery",
    )
    parser.add_argument(
        "--cells",
        action="store_true",
        help="After transfer, learn stable spatial cells before falling back to pattern repair",
    )
    parser.add_argument(
        "--motion",
        action="store_true",
        help="After stable cells, learn compatibility of moving components and scene",
    )
    parser.add_argument(
        "--damage",
        action="store_true",
        help="Check detected mobile parts for synthetic damage after inventory and length decisions",
    )
    parser.add_argument(
        "--repair",
        action="store_true",
        help="Refine regional warnings with healthy patch reconstruction after mobile damage checks",
    )
    parser.add_argument(
        "--pairs",
        action="store_true",
        help="Learn reciprocal material mixing from other collections after local repair",
    )
    parser.add_argument(
        "--palette",
        action="store_true",
        help="Review empty masks with spatial palettes and transferred outlines",
    )
    parser.add_argument(
        "--paired-damage",
        action="store_true",
        help="Review appearance and continuity of paired components after spatial palettes",
    )
    parser.add_argument(
        "--cell-damage",
        action="store_true",
        help="Review stable cells for damaged and foreign components after paired damage",
    )
    parser.add_argument(
        "--relative-patch",
        action="store_true",
        help="Review local appearance relative to learned mobile components",
    )
    parser.add_argument(
        "--material-spread",
        action="store_true",
        help="Recognize dispersed substitutions between discovered material regions",
    )
    parser.add_argument(
        "--patch-palette",
        action="store_true",
        help="Learn a shared outline for unusual local color averages",
    )
    parser.add_argument(
        "--joint-residue",
        action="store_true",
        help="Assign distinct mobile parts before looking for unexplained texture",
    )
    parser.add_argument(
        "--available-space",
        action="store_true",
        help="Estimate free space and reconcile missing mobile components",
    )
    parser.add_argument(
        "--span-confirmation",
        action="store_true",
        help="Check uncertain length warnings against recurring contour profiles",
    )
    parser.add_argument(
        "--opening",
        action="store_true",
        help="Learn to locate exposed background inside a healthy outline",
    )
    parser.add_argument(
        "--local-vote",
        action="store_true",
        help="Distinguish local appearance changes from assortment errors",
    )
    parser.add_argument(
        "--stable-texture",
        action="store_true",
        help="Locate unusual patches in stable material regions",
    )
    parser.add_argument(
        "--layout-vote",
        action="store_true",
        help="Check spatial consistency before marking a whole assortment",
    )
    parser.add_argument(
        "--repeated-surface",
        action="store_true",
        help="Inspect repeating surface details and dim extra objects",
    )
    parser.add_argument(
        "--color-review",
        action="store_true",
        help="Recheck local mobile-part alerts against two healthy color palettes",
    )
    parser.add_argument(
        "--residue-review",
        action="store_true",
        help="Review unassigned material when paired length matching fails",
    )
    parser.add_argument(
        "--end-surface",
        action="store_true",
        help="Inspect learned part ends for changes in surface appearance",
    )
    parser.add_argument(
        "--free-ends",
        action="store_true",
        help="Recognize exposed ends and infer missing attachment positions",
    )
    parser.add_argument(
        "--smooth-insert",
        action="store_true",
        help="Inspect smooth extra objects using learned motion bounds and paired edges",
    )
    parser.add_argument(
        "--single-surface",
        action="store_true",
        help="Refine broad alerts using individually matched component surfaces",
    )
    parser.add_argument(
        "--contour-inventory",
        action="store_true",
        help="Verify length alarms with independent contours and unexplained material",
    )
    parser.add_argument(
        "--color-support",
        action="store_true",
        help="Separate surface marks from isolated objects using learned texture",
    )
    parser.add_argument(
        "--radial-review",
        action="store_true",
        help="Inspect additional scales and angular textures of learned compact parts",
    )
    parser.add_argument(
        "--sector-completion",
        action="store_true",
        help="Estimate broken sections with a network trained on synthetic erasures",
    )
    parser.add_argument(
        "--insert-boundary",
        action="store_true",
        help="Refine extra objects with a network trained on synthetic insertions",
    )
    parser.add_argument(
        "--tip-context",
        action="store_true",
        help="Inspect conflicting lengths with periodic texture and nearby rough edges",
    )
    parser.add_argument(
        "--boundary-support",
        action="store_true",
        help="Limit edge spill around openings using nearby interior evidence",
    )
    parser.add_argument(
        "--item-surface",
        action="store_true",
        help="Inspect item interiors with a network trained on artificial damage",
    )
    parser.add_argument(
        "--item-injury",
        action="store_true",
        help="Find local damage using synthetic tears in centered item crops",
    )
    parser.add_argument(
        "--peak-context",
        action="store_true",
        help="Compare item damage predictions with a second network trained on shadows",
    )
    parser.add_argument(
        "--transition",
        action="store_true",
        help="Learn a shared damage outline from local color transitions",
    )
    parser.add_argument(
        "--material-presence",
        action="store_true",
        help="Check learned regions for missing color ranges",
    )
    parser.add_argument(
        "--direction-review",
        action="store_true",
        help="Reconcile ambiguous orientations using predicted partner lengths",
    )
    parser.add_argument(
        "--missing-surface",
        action="store_true",
        help="Learn missing surface outlines from simulated occlusions",
    )
    parser.add_argument(
        "--surface-mark",
        action="store_true",
        help="Inspect narrow marks using a shared synthetic scratch network",
    )
    parser.add_argument(
        "--joint-completion",
        action="store_true",
        help="Estimate missing intervals when both detected parts are truncated",
    )
    parser.add_argument(
        "--exchange-extent",
        action="store_true",
        help="Learn both possible locations for a repeated length",
    )
    parser.add_argument(
        "--divider-context",
        action="store_true",
        help="Reconstruct hidden divider profiles from visible boundaries",
    )
    parser.add_argument(
        "--cell-outline",
        action="store_true",
        help="Refine excess material using learned full-resolution outlines",
    )
    parser.add_argument(
        "--exposed-region",
        action="store_true",
        help="Estimate exposed background inside adjacent material regions",
    )
    parser.add_argument(
        "--frame-choice",
        action="store_true",
        help="Resolve whole-part versus internal motion with learned frame scores",
    )
    parser.add_argument(
        "--surplus-vote",
        action="store_true",
        help="Recheck surplus candidates across quarter turns before rejecting length exchanges",
    )
    parser.add_argument(
        "--gap-reflection",
        action="store_true",
        help="Learn unusual reflections between recurring items from synthetic highlights",
    )
    parser.add_argument(
        "--item-density",
        action="store_true",
        help="Compare learned texture likelihood and healthy neighbors inside recurring items",
    )
    parser.add_argument(
        "--density-review",
        action="store_true",
        help="Review empty predictions with a full-image texture density model",
    )
    args = parser.parse_args()
    check(
        args.roots,
        spans=args.spans,
        links=args.links,
        transfer=args.transfer,
        cells=args.cells,
        motion=args.motion,
        damage=args.damage,
        repair=args.repair,
        pairs=args.pairs,
        palette=args.palette,
        paired_damage=args.paired_damage,
        cell_damage=args.cell_damage,
        relative_patch=args.relative_patch,
        material_spread=args.material_spread,
        patch_palette=args.patch_palette,
        joint_residue=args.joint_residue,
        available_space=args.available_space,
        span_confirmation=args.span_confirmation,
        opening=args.opening,
        local_vote=args.local_vote,
        stable_texture=args.stable_texture,
        layout_vote=args.layout_vote,
        repeated_surface=args.repeated_surface,
        color_review=args.color_review,
        residue_review=args.residue_review,
        end_surface=args.end_surface,
        free_ends=args.free_ends,
        smooth_insert=args.smooth_insert,
        single_surface=args.single_surface,
        contour_inventory=args.contour_inventory,
        color_support=args.color_support,
        radial_review=args.radial_review,
        sector_completion=args.sector_completion,
        insert_boundary=args.insert_boundary,
        tip_context=args.tip_context,
        boundary_support=args.boundary_support,
        item_surface=args.item_surface,
        item_injury=args.item_injury,
        peak_context=args.peak_context,
        transition=args.transition,
        material_presence=args.material_presence,
        direction_review=args.direction_review,
        missing_surface=args.missing_surface,
        surface_mark=args.surface_mark,
        joint_completion=args.joint_completion,
        exchange_extent=args.exchange_extent,
        divider_context=args.divider_context,
        cell_outline=args.cell_outline,
        exposed_region=args.exposed_region,
        frame_choice=args.frame_choice,
        surplus_vote=args.surplus_vote,
        gap_reflection=args.gap_reflection,
        item_density=args.item_density,
        density_review=args.density_review,
    )
