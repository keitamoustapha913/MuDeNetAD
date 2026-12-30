"""Audit unordered region prediction and pixel localization across five collections."""

import argparse
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from localization_metrics import load_mask

from . import site_set_completion as sets
from .data import load_normals, read
from .site_distant_swap_dice import summarize


def auc(scores, logical):
    positive = logical.sum()
    if not 0 < positive < len(scores):
        return np.full(scores.shape[1], np.nan)
    ranks = rankdata(scores, axis=0)
    return (ranks[logical].sum(0) - positive * (positive + 1) / 2) / (
        positive * (len(scores) - positive)
    )


def score(group, data, models, root, images, paths, support, validation_count):
    memory, (evidence, _, _) = models[root]
    nets = [sets.transfer(models, root, s) for s in (42, 7)]
    (_, train), (_, val), (indices, test) = data
    healthy = sets.errors(memory, evidence, val, nets)
    costs = sets.errors(memory, evidence, test, nets)[:, :, :7]
    logical = np.array([paths[i].parent.name != "good" for i in indices])
    print(
        root.name,
        group,
        len(train),
        len(val),
        len(indices) - logical.sum(),
        logical.sum(),
        flush=True,
    )
    print(
        "error",
        healthy.mean((0, 1)).round(4).tolist(),
        "auc",
        auc(costs.mean(1), logical).round(4).tolist(),
        flush=True,
    )
    stable = len(val) == validation_count
    flags = costs > healthy[:, :, :7].max((0, 1))
    choices = dict(zip(indices, flags[:, :, [0, 5, 6]], strict=True))
    rows = []
    for i, (path, image) in enumerate(zip(paths, images, strict=True)):
        options = sets.masks(group, image, choices.get(i), support, stable)
        target = (
            np.zeros(image.shape[:2], bool)
            if path.parent.name == "good"
            else load_mask(root, path.parent.name, path, image.shape[:2])
        )
        rows.append(
            [[mask.sum(), target.sum(), (mask & target).sum()] for mask in options]
        )
    return np.asarray(rows)


def profile_scores(
    root,
    images,
    paths,
    result,
    sizes,
    nets,
    views=False,
    visible_group=None,
    package_surfaces=False,
    component_edits=False,
    surplus_parts=False,
    span_review=False,
    blended_parts=False,
    attachment_identity=False,
    profile_inventory=False,
    pair_support=False,
    profile_direction=False,
    profile_interference=False,
    joint_profiles=False,
    single_profile=False,
    profile_erasure=False,
    profile_texture=False,
    profile_photos=False,
    endpoint_search=False,
    endpoint_circle=False,
):
    from . import site_profile_completion as profiles

    views = views or visible_group is not None
    train, val, test = images
    shape = train.shape[1:3]
    rows = []
    for index, seed in enumerate((42, 7)):
        trained = profiles.fit(
            train, sizes, seed, with_indices=visible_group is not None
        )
        if trained is None:
            return None
        model, pairs, selected = trained[:3]
        review = None
        visibility = []
        if visible_group is not None:
            from . import site_visible_parts

            review = site_visible_parts.review(
                images,
                visible_group,
                result,
                pairs,
                trained[3],
                seed,
                package_surfaces=package_surfaces,
                component_edits=component_edits,
                **({"visibility": visibility} if single_profile else {}),
            )
        surplus = None
        if surplus_parts and review is not None:
            from . import site_surplus_parts

            surplus = site_surplus_parts.train_review(images, result, seed)
        if views:
            from . import site_profile_views

            masks = site_profile_views.evaluate(
                model,
                pairs,
                selected,
                val,
                test,
                nets[index],
                seed,
                shape,
                result,
                4 + index,
                with_fallback=surplus is not None,
                span_review=span_review,
                profile_inventory=profile_inventory,
                pair_support=pair_support,
                profile_direction=profile_direction,
                profile_interference=profile_interference,
                joint_profiles=joint_profiles,
                **(
                    {
                        "visibility": visibility[0],
                        "profile_erasure": profile_erasure,
                        "profile_texture": profile_texture,
                        "photo_training": train if profile_photos else None,
                        "endpoint_search": endpoint_search,
                        "endpoint_circle": endpoint_circle,
                    }
                    if visibility
                    else {}
                ),
                attachment_identity=attachment_identity and review is not None,
                blend_indices=trained[3]
                if blended_parts and visible_group is not None
                else None,
            )
        else:
            validation = [profiles.dense.observe(im, model) for im in val]
            records = [profiles.dense.observe(im, model) for im in test]
            options = profiles.masks(
                model, pairs, validation, records, nets[index], shape
            )
            masks = profiles.merge(result, 4 + index, options, shape)
        scores = []
        for i, (path, group) in enumerate(zip(paths, masks, strict=True)):
            if review is not None:
                if joint_profiles:
                    *group, members = group
                if attachment_identity:
                    *group, attachment = group
                if span_review:
                    *group, confirmed = group
                complete = False
                if pair_support:
                    *group, complete = group
                mask = review(i, group[4], True) if complete else review(i, group[4])
                if surplus is not None:
                    *group, fallback = group
                    # Keep more specific outlines from the damage review.
                    if mask is group[4]:
                        mask = surplus(i, mask, fallback)
                if span_review and mask is group[4]:
                    mask = confirmed
                    if complete and result[0][2][i, -2, 2] > result[1]:
                        mask = np.zeros_like(mask)
                if (
                    attachment_identity
                    and attachment is not None
                    and 0 < mask.sum() < 0.03 * mask.size
                ):
                    mask = attachment
                if joint_profiles:
                    from . import site_joint_profiles

                    mask = site_joint_profiles.reconcile(mask, members)
                group = [*group, mask]
            target = (
                np.zeros(shape, bool)
                if path.parent.name == "good"
                else load_mask(root, path.parent.name, path, shape)
            )
            scores.append([[m.sum(), target.sum(), (m & target).sum()] for m in group])
        scores = np.asarray(scores)
        print(
            root.name,
            "profile views" if views else "profiles",
            seed,
            len(pairs),
            [a.round(3).tolist() for a in summarize(scores)],
            flush=True,
        )
        rows.append(scores[:, -1 if review is not None else (4 if views else 1)])
    return np.stack(rows, axis=1)


def template_scores(
    root,
    group,
    models,
    paths,
    families=False,
    profiles=False,
    views=False,
    visible=False,
    package_surfaces=False,
    component_edits=False,
    surplus_parts=False,
    span_review=False,
    blended_parts=False,
    attachment_identity=False,
    profile_inventory=False,
    pair_support=False,
    profile_direction=False,
    profile_interference=False,
    joint_profiles=False,
    single_profile=False,
    profile_erasure=False,
    profile_texture=False,
    profile_photos=False,
    endpoint_search=False,
    endpoint_circle=False,
):
    from . import site_template_completion as template

    visible = visible or package_surfaces
    views = views or visible
    nets = [sets.transfer(models, root, s) for s in (42, 7)]
    train = load_normals(root / "train/good")
    val = load_normals(root / "validation/good")
    test = np.stack([read(p) for p in paths])
    result = template.evaluate(group, (train, val, test), nets)
    extra = None
    if (profiles or views) and result is not None:
        from . import extent_sets

        sizes = extent_sets.modes([extent_sets.proposals(im) for im in train[::3]])
        measured = profile_scores(
            root,
            (train, val, test),
            paths,
            result,
            sizes,
            nets,
            views,
            group if visible else None,
            package_surfaces=package_surfaces,
            component_edits=component_edits,
            surplus_parts=surplus_parts,
            span_review=span_review,
            blended_parts=blended_parts,
            profile_inventory=profile_inventory,
            pair_support=pair_support,
            profile_direction=profile_direction,
            profile_interference=profile_interference,
            joint_profiles=joint_profiles,
            single_profile=single_profile,
            profile_erasure=profile_erasure,
            profile_texture=profile_texture,
            profile_photos=profile_photos,
            endpoint_search=endpoint_search,
            endpoint_circle=endpoint_circle,
            attachment_identity=attachment_identity,
        )
        if measured is not None:
            return measured
    if families:
        from . import site_family_completion

        sizes, extra = site_family_completion.evaluate((train, val, test), result, nets)
        print(
            root.name,
            "lengths",
            sizes,
            "thresholds",
            None if extra is None else extra[0],
            flush=True,
        )
        if extra is not None:
            result = (*result[:-1], extra[1])
    if result is None:
        print(root.name, "template declined", flush=True)
        return None
    shape = train.shape[1:3]
    rows = []
    outlined = []
    for image, p, masks in zip(test, paths, template.masks(result, shape), strict=True):
        if extra is not None:
            options = masks[3:5]
            if any(
                m.any() and not b.any() for m, b in zip(options, masks[:2], strict=True)
            ):
                replacement = site_family_completion.repeated_outline(
                    image, sizes, extra[2], extra[0]
                )
                if replacement is not None:
                    options = [
                        replacement if m.any() and not b.any() else m
                        for m, b in zip(options, masks[:2], strict=True)
                    ]
        target = (
            np.zeros(shape, bool)
            if p.parent.name == "good"
            else load_mask(root, p.parent.name, p, shape)
        )
        rows.append([[m.sum(), target.sum(), (m & target).sum()] for m in masks])
        if extra is not None:
            outlined.append(
                [[m.sum(), target.sum(), (m & target).sum()] for m in options]
            )
    if outlined:
        print(
            root.name,
            "outline control",
            [a.round(3).tolist() for a in summarize(np.asarray(outlined))],
            flush=True,
        )
    rows = np.asarray(rows)
    print(
        root.name,
        "template",
        result[1:3],
        result[3].tolist(),
        [a.round(3).tolist() for a in summarize(rows)],
        flush=True,
    )
    return rows[:, -3:-1]


def conservation_scores(
    root,
    group,
    paths,
    *,
    paired=False,
    location=False,
    variants=False,
    inventory=False,
    mixed=False,
    surfaces=False,
    cell_surfaces=False,
    extensions=False,
    departures_review=False,
    scene_review=False,
    reconstruction=False,
    cell_identity=False,
    cell_direction=False,
    cell_centerline=False,
    paired_offsets=False,
    link_proposals=None,
    item_vacancy=False,
    misplaced_texture=False,
    crop_inventory=False,
    material_boundary=False,
    paired_margins=False,
    loose_ends=False,
):
    from . import site_cell_conservation, site_pair_attention, site_patch_location

    train = load_normals(root / "train/good")
    val = load_normals(root / "validation/good")
    test = np.stack([read(p) for p in paths])

    method = site_pair_attention if paired else site_cell_conservation
    name = "pair attention" if paired else "conservation"
    if location:
        method, name = site_patch_location, "patch location"
    if variants:
        from . import site_variant_templates

        method, name = site_variant_templates, "variant templates"
    options = {"inventory": True} if inventory and method is site_patch_location else {}
    if options:
        name = "material interleaving" if mixed else "part inventory"
        options["mixed"] = mixed
        if departures_review:
            options["departures_review"] = True
            name = "regional departures"
            if item_vacancy:
                options["item_vacancy"] = True
                name = "item vacancy"
            if misplaced_texture:
                options["misplaced_texture"] = True
                name = "misplaced texture"
            if crop_inventory:
                options["crop_inventory"] = True
                name = "crop inventory"
            if material_boundary:
                options["material_boundary"] = True
                name = "material boundary"
    if scene_review and method is site_variant_templates:
        options["scene_review"] = True
        name = "frame and scene review"
    if surfaces and method is site_pair_attention:
        name = "paired surfaces"
        options["surfaces"] = True
    if paired_offsets and method is site_pair_attention:
        name = "paired offsets"
        options["paired_offsets"] = True
    if paired_margins and method is site_pair_attention:
        name = "paired margins"
        options["paired_margins"] = True
    if loose_ends and method is site_pair_attention:
        name = "loose ends"
        options["loose_ends"] = True
    if link_proposals is not None and method is site_pair_attention:
        options["link_proposals"] = link_proposals
    if cell_surfaces and method is site_cell_conservation:
        name = "cell surfaces"
        options["surfaces"] = True
    if extensions and method is site_cell_conservation:
        name = "cell extensions"
        options["extensions"] = True
    if reconstruction and method is site_cell_conservation:
        name = "cell reconstruction"
        options["reconstruction"] = True
    if cell_identity and method is site_cell_conservation:
        name = "cell identity"
        options["identity"] = True
    if cell_direction and method is site_cell_conservation:
        name = "cell direction"
        options["direction"] = True
    if cell_centerline and method is site_cell_conservation:
        name = "cell centerline"
        options["centerline"] = True
    result = method.evaluate((train, val, test), group, **options)
    if result is None:
        print(root.name, name, "declined", flush=True)
        return None
    costs, options = result
    shape = train.shape[1:3]
    rows = []
    for p, masks in zip(paths, options, strict=True):
        target = (
            np.zeros(shape, bool)
            if p.parent.name == "good"
            else load_mask(root, p.parent.name, p, shape)
        )
        rows.append([[m.sum(), target.sum(), (m & target).sum()] for m in masks])
    rows = np.asarray(rows)
    print(
        root.name,
        name,
        costs,
        [a.round(3).tolist() for a in summarize(rows)],
        flush=True,
    )
    if variants:
        return rows[:, 2:4]
    if location:
        return rows[:, [2, 5]]
    if paired:
        partial = rows[rows[:, 0, 1] < np.prod(shape)]
        print(
            root.name,
            "partial",
            [a.round(3).tolist() for a in summarize(partial)],
            flush=True,
        )
        return rows[:, 2:4]
    return rows[:, 1:]


def metrics(rows, categories):
    """Include healthy false positives once in each relevant pooled score."""
    labels = np.asarray(categories)
    names = ("logical_anomalies", "structural_anomalies")
    if labels.shape != (len(rows),) or set(labels) != {"good", *names}:
        raise ValueError(
            "Expected good, logical and structural labels for each collection"
        )
    p, a, h = rows.transpose(2, 0, 1)
    if (
        np.any(rows < 0)
        or np.any(h > np.minimum(p, a))
        or np.any(a != a[:, :1])
        or np.any((a[:, 0] == 0) != (labels == "good"))
    ):
        raise ValueError("Inconsistent localization pixel counts")
    return {
        label: summarize(rows[(labels == "good") | (labels == label)])
        for label in names
    } | {"combined": summarize(rows)}


def report(name, rows, categories):
    for category, values in metrics(rows, categories).items():
        print(name, category, [a.round(3).tolist() for a in values], flush=True)


def chromatic_scores(root, paths, prior):
    """Fit on healthy images only. Read annotations after choosing an outline."""
    from . import site_chromatic_shift as shift

    train = load_normals(root / "train/good")
    val = load_normals(root / "validation/good")
    models = [shift.fit(train, val, seed) for seed in (42, 7)]
    return review_scores(root, paths, prior, models, shift.propose)


def coating_scores(root, paths, prior):
    from . import site_surface_coating as coating

    return template_review(root, paths, prior, coating)


def template_review(root, paths, prior, method, **kwargs):
    models = method.fit(
        load_normals(root / "train/good"),
        load_normals(root / "validation/good"),
        **kwargs,
    )
    if models is None:
        return prior
    return review_scores(root, paths, prior, models, method.propose)


def review_scores(root, paths, prior, models, propose):
    rows = prior.copy()
    for i, path in enumerate(paths):
        image = read(path)
        for j, model in enumerate(models):
            mask = propose(model, image, prior[i, j, 0])
            if mask is None:
                continue
            overlap = 0
            if path.parent.name != "good":
                truth = load_mask(root, path.parent.name, path, mask.shape)
                overlap = (mask & truth).sum()
            rows[i, j, 0] = mask.sum()
            rows[i, j, 2] = overlap
    return rows


def supplement_links(root, paths, prior, proposals):
    return supplement_empty(
        root, paths, prior, {(i, column - 2): m for (i, column), m in proposals.items()}
    )


def supplement_empty(root, paths, prior, proposals):
    """Preserve every existing warning, independently for each seed."""
    rows = prior.copy()
    for (i, j), mask in proposals.items():
        if rows[i, j, 0]:
            continue
        path = paths[i]
        rows[i, j, 0] = mask.sum()
        if path.parent.name != "good":
            truth = load_mask(root, path.parent.name, path, mask.shape)
            rows[i, j, 2] = (mask & truth).sum()
    return rows


def item_depth_scores(root, group, paths, prior, *, material_inserts=False):
    from . import site_item_depth

    images = [
        load_normals(root / "train/good"),
        load_normals(root / "validation/good"),
        np.stack([read(p) for p in paths]),
    ]
    proposals = site_item_depth.review(images, group)
    rows = supplement_empty(
        root,
        paths,
        prior,
        {(i, j): mask for i, mask in proposals.items() for j in range(prior.shape[1])},
    )

    if material_inserts:
        from . import site_material_inserts

        rows = supplement_empty(
            root, paths, rows, site_material_inserts.review(images, group)
        )
    return rows


def disruption_scores(root, paths, prior, *, boundary_group=None):
    from . import site_surface_disruption

    images = [
        load_normals(root / "train/good"),
        load_normals(root / "validation/good"),
        np.stack([read(p) for p in paths]),
    ]
    proposals = site_surface_disruption.review(images, prior[:, :, 0] > 0)
    rows = supplement_empty(root, paths, prior, proposals)
    if boundary_group is not None:
        from . import site_cell_boundaries

        proposals = site_cell_boundaries.review(images, boundary_group)
        rows = supplement_empty(root, paths, rows, proposals)
    return rows


def run(
    roots,
    families=False,
    profiles=False,
    views=False,
    conservation=False,
    paired=False,
    location=False,
    variants=False,
    inventory=False,
    all_defects=False,
    local_appearance=False,
    visible=False,
    mixed=False,
    surfaces=False,
    cell_surfaces=False,
    extensions=False,
    package_surfaces=False,
    chromatic=False,
    departures_review=False,
    scene_review=False,
    reconstruction=False,
    component_edits=False,
    surplus_parts=False,
    span_review=False,
    blended_parts=False,
    attachment_identity=False,
    cell_identity=False,
    cell_direction=False,
    cell_centerline=False,
    profile_inventory=False,
    surface_coating=False,
    edge_completion=False,
    faint_parts=False,
    insert_shapes=False,
    template_gaps=False,
    conditional_tint=False,
    pair_support=False,
    template_scale=False,
    paired_offsets=False,
    link_continuity=False,
    item_depth=False,
    material_inserts=False,
    surface_disruption=False,
    cell_boundaries=False,
    item_vacancy=False,
    depression=False,
    material_mixture=False,
    material_frame=False,
    misplaced_texture=False,
    profile_direction=False,
    profile_interference=False,
    joint_profiles=False,
    crop_inventory=False,
    material_boundary=False,
    paired_margins=False,
    loose_ends=False,
    single_profile=False,
    profile_erasure=False,
    profile_texture=False,
    profile_photos=False,
    endpoint_search=False,
    endpoint_circle=False,
    gap_context=False,
    item_context=False,
):
    if len(roots) != 5 or len({p.resolve() for p in roots}) != 5:
        raise ValueError("Expected five different collections")
    gap_context = gap_context or item_context
    endpoint_circle = endpoint_circle or gap_context
    endpoint_search = endpoint_search or endpoint_circle
    profile_photos = profile_photos or endpoint_search
    profile_texture = profile_texture or profile_photos
    profile_erasure = profile_erasure or profile_texture
    single_profile = single_profile or profile_erasure
    loose_ends = loose_ends or single_profile
    paired_margins = paired_margins or loose_ends
    material_boundary = material_boundary or paired_margins
    crop_inventory = crop_inventory or material_boundary
    joint_profiles = joint_profiles or crop_inventory
    profile_interference = profile_interference or joint_profiles
    profile_direction = profile_direction or profile_interference
    misplaced_texture = misplaced_texture or profile_direction
    material_frame = material_frame or misplaced_texture
    material_mixture = material_mixture or material_frame
    depression = depression or material_mixture
    item_vacancy = item_vacancy or depression
    cell_boundaries = cell_boundaries or item_vacancy
    surface_disruption = surface_disruption or cell_boundaries
    material_inserts = material_inserts or surface_disruption
    item_depth = item_depth or material_inserts
    link_continuity = link_continuity or item_depth
    paired_offsets = paired_offsets or link_continuity
    template_scale = template_scale or paired_offsets
    pair_support = pair_support or template_scale
    conditional_tint = conditional_tint or pair_support
    template_gaps = template_gaps or conditional_tint
    insert_shapes = insert_shapes or template_gaps
    faint_parts = faint_parts or insert_shapes
    edge_completion = edge_completion or faint_parts
    surface_coating = surface_coating or edge_completion
    profile_inventory = profile_inventory or surface_coating
    cell_centerline = cell_centerline or profile_inventory
    cell_direction = cell_direction or cell_centerline
    cell_identity = cell_identity or cell_direction
    attachment_identity = attachment_identity or cell_identity
    blended_parts = blended_parts or attachment_identity
    span_review = span_review or blended_parts
    surplus_parts = surplus_parts or span_review
    component_edits = component_edits or surplus_parts
    reconstruction = reconstruction or component_edits
    scene_review = scene_review or reconstruction
    departures_review = departures_review or scene_review
    chromatic = chromatic or departures_review
    package_surfaces = package_surfaces or chromatic
    extensions = extensions or package_surfaces
    cell_surfaces = cell_surfaces or extensions
    surfaces = surfaces or cell_surfaces
    mixed = mixed or surfaces
    visible = visible or mixed
    all_defects = all_defects or local_appearance or visible
    inventory = inventory or all_defects
    variants = variants or inventory
    location = location or variants
    paired = paired or location
    groups = {}
    models = {}
    for root in roots:
        train = load_normals(root / "train/good")
        val = load_normals(root / "validation/good")
        paths = sorted((root / "test/good").glob("*.png")) + sorted(
            (root / "test/logical_anomalies").glob("*.png")
        )
        if all_defects:
            paths.extend(sorted((root / "test/structural_anomalies").glob("*.png")))
        group = sets.discover(train)
        if group is None:
            raise ValueError(f"No repeated sets for {root}")
        data = [
            sets.collect(group, images) for images in (train, val, map(read, paths))
        ]
        models[root] = sets.prepare(data[0][1])
        groups[root] = group, data, paths, sets.envelope(group, train), len(val)
    all_rows = []
    routed = []
    categories = []
    reviewed = []
    for root, (group, data, paths, support, n) in groups.items():
        rows = score(group, data, models, root, map(read, paths), paths, support, n)
        print(root.name, [x.round(3).tolist() for x in summarize(rows)], flush=True)
        all_rows.append(rows)
        alternative = (
            conservation_scores(
                root, group, paths, variants=True, scene_review=scene_review
            )
            if variants
            else None
        )
        regional = False
        if alternative is None and location:
            alternative = conservation_scores(
                root,
                group,
                paths,
                location=True,
                inventory=inventory,
                mixed=mixed,
                departures_review=departures_review,
                item_vacancy=item_vacancy,
                misplaced_texture=misplaced_texture,
                crop_inventory=crop_inventory,
                material_boundary=material_boundary,
            )
            regional = alternative is not None
        if alternative is None and (conservation or paired):
            alternative = conservation_scores(
                root,
                group,
                paths,
                cell_surfaces=cell_surfaces,
                extensions=extensions,
                reconstruction=reconstruction,
                cell_identity=cell_identity,
                cell_direction=cell_direction,
                cell_centerline=cell_centerline,
            )
        link_proposals = {} if link_continuity else None
        if paired and alternative is None:
            alternative = conservation_scores(
                root,
                group,
                paths,
                paired=True,
                surfaces=surfaces,
                paired_offsets=paired_offsets,
                paired_margins=paired_margins,
                loose_ends=loose_ends,
                link_proposals=link_proposals,
            )
        use_templates = alternative is None
        if use_templates:
            alternative = template_scores(
                root,
                group,
                models,
                paths,
                families,
                profiles,
                views or conservation or paired,
                visible,
                package_surfaces=package_surfaces,
                component_edits=component_edits,
                surplus_parts=surplus_parts,
                span_review=span_review,
                blended_parts=blended_parts,
                profile_inventory=profile_inventory,
                pair_support=pair_support,
                profile_direction=profile_direction,
                profile_interference=profile_interference,
                joint_profiles=joint_profiles,
                single_profile=single_profile,
                profile_erasure=profile_erasure,
                profile_texture=profile_texture,
                profile_photos=profile_photos,
                endpoint_search=endpoint_search,
                endpoint_circle=endpoint_circle,
                attachment_identity=attachment_identity,
            )
        routed.append(rows[:, [3, 4]] if alternative is None else alternative)
        if chromatic:
            routed[-1] = chromatic_scores(root, paths, routed[-1])
        if surface_coating and use_templates and alternative is not None:
            routed[-1] = coating_scores(root, paths, routed[-1])
            if edge_completion:
                from . import site_edge_completion

                routed[-1] = template_review(
                    root, paths, routed[-1], site_edge_completion
                )
            if faint_parts:
                from . import site_faint_parts

                routed[-1] = template_review(root, paths, routed[-1], site_faint_parts)
            if insert_shapes:
                from . import site_insert_shapes

                routed[-1] = template_review(
                    root, paths, routed[-1], site_insert_shapes
                )
            if template_gaps:
                from . import site_template_gaps

                routed[-1] = template_review(
                    root, paths, routed[-1], site_template_gaps, group=group
                )
        if conditional_tint:
            from . import site_conditional_tint as tint

            model = tint.fit(
                load_normals(root / "train/good"),
                load_normals(root / "validation/good"),
            )
            if model is not None:
                routed[-1] = review_scores(
                    root, paths, routed[-1], [model] * routed[-1].shape[1], tint.propose
                )
        if template_scale and use_templates and alternative is not None:
            from . import site_template_scale

            routed[-1] = template_review(
                root, paths, routed[-1], site_template_scale, group=group
            )
        if item_depth and regional:
            routed[-1] = item_depth_scores(
                root, group, paths, routed[-1], material_inserts=material_inserts
            )
        if link_proposals:
            routed[-1] = supplement_links(root, paths, routed[-1], link_proposals)
        if surface_disruption:
            routed[-1] = disruption_scores(
                root,
                paths,
                routed[-1],
                boundary_group=group if cell_boundaries else None,
            )
        if (depression and regional) or material_mixture:
            images = [
                load_normals(root / "train/good"),
                load_normals(root / "validation/good"),
                np.stack([read(p) for p in paths]),
            ]
            if depression and regional:
                from . import site_depression

                proposals = site_depression.review(images, group)
                routed[-1] = supplement_empty(root, paths, routed[-1], proposals)
            if material_mixture:
                from . import site_material_mixture

                method = (
                    site_material_mixture.aligned_review
                    if material_frame
                    else site_material_mixture.review
                )
                proposals = method(images)
                routed[-1] = supplement_empty(root, paths, routed[-1], proposals)
            if gap_context:
                from . import site_gap_context as context

                changes = context.review(images, group)
                labels = [p.parent.name for p in paths]
                for mode in ("ridge", "neural", "agreement"):
                    updated = supplement_empty(
                        root, paths, routed[-1], context.select(changes, mode)
                    )
                    report(f"{root.name} gap {mode}", updated, labels)
                    if mode == "agreement":
                        routed[-1] = updated
            if item_context and regional:
                from . import site_item_context

                proposals = site_item_context.review(images, group, routed[-1][:, :, 0] > 0)
                routed[-1] = supplement_empty(root, paths, routed[-1], proposals)
            del images, proposals
        if all_defects:
            labels = [p.parent.name for p in paths]
            report(root.name, routed[-1], labels)
            categories.extend(labels)
            if local_appearance:
                from . import site_local_appearance as local

                model = local.fit(load_normals(root / "train/good"))
                thresholds = local.calibrate(
                    [
                        local.score(im, model)
                        for im in load_normals(root / "validation/good")
                    ]
                )

                def truth(path, shape, root=root):
                    if path.parent.name == "good":
                        return np.zeros(shape, bool)
                    return load_mask(root, path.parent.name, path, shape)

                updated = local.supplement(
                    routed[-1], paths, map(read, paths), model, thresholds, truth
                )
                reviewed.append(updated)
                report(root.name + " appearance", updated, labels)
    if reviewed:
        report("appearance", np.concatenate(reviewed), categories)
    if all_defects:
        report("routed", np.concatenate(routed), categories)
    print(
        "routed",
        [x.round(3).tolist() for x in summarize(np.concatenate(routed))],
        flush=True,
    )
    print(
        "all",
        [x.round(3).tolist() for x in summarize(np.concatenate(all_rows))],
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs=5, type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--families", action="store_true")
    mode.add_argument("--profiles", action="store_true")
    mode.add_argument("--profile-views", action="store_true")
    mode.add_argument("--conservation", action="store_true")
    mode.add_argument("--pair-attention", action="store_true")
    mode.add_argument("--patch-location", action="store_true")
    mode.add_argument("--part-inventory", action="store_true")
    mode.add_argument("--variant-templates", action="store_true")
    mode.add_argument(
        "--all-defects",
        action="store_true",
        help="Run the part inventory pipeline on every test photo and report each defect class",
    )
    mode.add_argument(
        "--local-appearance",
        action="store_true",
        help="Also check blank predictions for unusual color and texture",
    )
    mode.add_argument(
        "--visible-parts",
        action="store_true",
        help="Review whole-enclosure warnings with learned part visibility",
    )
    mode.add_argument(
        "--mixed-materials",
        action="store_true",
        help="Review the extent of disturbances inside discovered regions",
    )
    mode.add_argument(
        "--paired-surfaces",
        action="store_true",
        help="Review aligned pairs and their connecting regions using normal appearance",
    )
    mode.add_argument(
        "--cell-surfaces",
        action="store_true",
        help="Review the appearance of moving objects inside recurring regions",
    )
    mode.add_argument(
        "--cell-extensions",
        action="store_true",
        help="Learn synthetic bends and breaks on moving components",
    )
    mode.add_argument(
        "--package-surfaces",
        action="store_true",
        help="Review enclosure openings, component ends and unexplained texture",
    )
    mode.add_argument(
        "--chromatic-shift",
        action="store_true",
        help="Review all collections for learned local color changes",
    )
    mode.add_argument(
        "--regional-departures",
        action="store_true",
        help="Learn patch changes within discovered item and material regions",
    )
    mode.add_argument(
        "--scene-review",
        action="store_true",
        help="Inspect component borders and learn extended changes between appearance groups",
    )
    mode.add_argument(
        "--cell-reconstruction",
        action="store_true",
        help="Reconstruct missing ends from normal aligned component silhouettes",
    )
    mode.add_argument(
        "--component-edits",
        action="store_true",
        help="Learn masks for synthetic changes to repeated compact components",
    )
    mode.add_argument(
        "--surplus-parts",
        action="store_true",
        help="Verify extra candidates and outline the overrepresented component type",
    )
    mode.add_argument(
        "--span-review",
        action="store_true",
        help="Recheck lengths along full objects and inspect the remaining texture",
    )
    mode.add_argument(
        "--blended-parts",
        action="store_true",
        help="Learn residual foreground from blended normal parts",
    )
    mode.add_argument(
        "--attachment-identity",
        action="store_true",
        help="Learn which end of a shortened part should carry an attachment",
    )
    mode.add_argument(
        "--cell-identity",
        action="store_true",
        help="Recognize complete components under unfamiliar colors",
    )
    mode.add_argument(
        "--cell-direction",
        action="store_true",
        help="Infer missing material from the direction of a surviving extension",
    )
    mode.add_argument(
        "--cell-centerline",
        action="store_true",
        help="Predict the expected path of thin extensions from their bases",
    )
    mode.add_argument(
        "--profile-inventory",
        action="store_true",
        help="Check repeated profiles against independent evidence for another part",
    )
    mode.add_argument(
        "--surface-coating",
        action="store_true",
        help="Learn synthetic surface coatings on the template route",
    )
    mode.add_argument(
        "--edge-completion",
        action="store_true",
        help="Reconstruct normal opposing sides to localize missing packaging",
    )
    mode.add_argument(
        "--faint-parts",
        action="store_true",
        help="Recognize faint insertions using components discovered in normal photos",
    )
    mode.add_argument(
        "--insert-shapes",
        action="store_true",
        help="Learn reflective insertion outlines from synthetic shapes",
    )
    mode.add_argument(
        "--template-gaps",
        action="store_true",
        help="Learn missing sections of recurring compact components",
    )
    mode.add_argument(
        "--conditional-tint",
        action="store_true",
        help="Compare color with healthy pixels of the same brightness across all collections",
    )
    mode.add_argument(
        "--pair-support",
        action="store_true",
        help="Check disputed lengths against healthy contour pairs and residual texture",
    )
    mode.add_argument(
        "--template-scale",
        action="store_true",
        help="Search for extra copies at unfamiliar scales after confirming the inventory",
    )
    mode.add_argument(
        "--paired-offsets",
        action="store_true",
        help="Predict each attachment position from the opposite end of a discovered pair",
    )
    mode.add_argument(
        "--link-continuity",
        action="store_true",
        help="Learn to locate interruptions using synthetic link edits on healthy pairs",
    )
    mode.add_argument(
        "--item-depth",
        action="store_true",
        help="Compare texture within repeated items at similar distances from their centers",
    )
    mode.add_argument(
        "--material-inserts",
        action="store_true",
        help="Learn to locate synthetic foreign material in discovered compartments",
    )
    mode.add_argument(
        "--surface-disruption",
        action="store_true",
        help="Learn synthetic surface damage and calibrate unusual edges across all products",
    )
    mode.add_argument(
        "--cell-boundaries",
        action="store_true",
        help="Predict missing boundaries from the other boundaries between discovered cells",
    )
    mode.add_argument(
        "--item-vacancy",
        action="store_true",
        help="Narrow whole compartment warnings to learned vacant positions",
    )
    mode.add_argument(
        "--depression",
        action="store_true",
        help="Learn local surface depressions within repeated items",
    )
    mode.add_argument(
        "--material-mixture",
        action="store_true",
        help="Learn recurring color mixtures within discovered materials",
    )
    mode.add_argument(
        "--material-frame",
        action="store_true",
        help="Orient the material mixture review using normal training photos",
    )
    mode.add_argument(
        "--misplaced-texture",
        action="store_true",
        help="Localize material that appears outside its learned compartment",
    )
    mode.add_argument(
        "--profile-direction",
        action="store_true",
        help="Learn directions for overlapping profiles from normal endpoint pairs",
    )
    mode.add_argument(
        "--profile-interference",
        action="store_true",
        help="Remeasure uncertain endpoints after hiding neighboring components",
    )
    mode.add_argument(
        "--joint-profiles",
        action="store_true",
        help="Match competing component observations jointly across reflections",
    )
    mode.add_argument(
        "--crop-inventory",
        action="store_true",
        help="Learn recurring type counts directly from groups of image crops",
    )
    mode.add_argument(
        "--material-boundary",
        action="store_true",
        help="Localize material beyond the normal range of a learned boundary",
    )
    mode.add_argument(
        "--paired-margins",
        action="store_true",
        help="Estimate support margins from the opposite component and link color",
    )
    mode.add_argument(
        "--loose-ends",
        action="store_true",
        help="Infer a missing partner's extent from the surviving attachment and free link end",
    )
    mode.add_argument(
        "--single-profile",
        action="store_true",
        help="Check if opposite detections leave enough evidence for another part",
    )
    mode.add_argument(
        "--profile-erasure",
        action="store_true",
        help="Learn missing parts by hiding individual components on healthy maps",
    )
    mode.add_argument(
        "--profile-texture",
        action="store_true",
        help="Learn to distinguish missing parts from weak visibility using texture",
    )
    mode.add_argument(
        "--profile-photos",
        action="store_true",
        help="Teach the missing-part review with partial and full photo edits",
    )
    mode.add_argument(
        "--item-context",
        action="store_true",
        help="Estimate normal patch appearance given its location inside an item",
    )
    mode.add_argument(
        "--gap-context",
        action="store_true",
        help="Learn the surface between repeated items and inspect reflections",
    )
    mode.add_argument(
        "--endpoint-circle",
        action="store_true",
        help="Combine direction and tip scores across a full rotation for reliable pairs",
    )
    mode.add_argument(
        "--endpoint-search",
        action="store_true",
        help="Jointly estimate ambiguous component directions and endpoints",
    )
    args = parser.parse_args()
    run(
        args.roots,
        args.families,
        args.profiles,
        args.profile_views,
        args.conservation,
        args.pair_attention,
        args.patch_location,
        args.variant_templates,
        args.part_inventory,
        args.all_defects,
        args.local_appearance,
        args.visible_parts,
        args.mixed_materials,
        args.paired_surfaces,
        args.cell_surfaces,
        args.cell_extensions,
        args.package_surfaces,
        args.chromatic_shift,
        args.regional_departures,
        args.scene_review,
        args.cell_reconstruction,
        args.component_edits,
        args.surplus_parts,
        args.span_review,
        args.blended_parts,
        args.attachment_identity,
        args.cell_identity,
        args.cell_direction,
        args.cell_centerline,
        args.profile_inventory,
        args.surface_coating,
        args.edge_completion,
        args.faint_parts,
        args.insert_shapes,
        args.template_gaps,
        args.conditional_tint,
        args.pair_support,
        args.template_scale,
        args.paired_offsets,
        args.link_continuity,
        args.item_depth,
        args.material_inserts,
        args.surface_disruption,
        args.cell_boundaries,
        args.item_vacancy,
        args.depression,
        args.material_mixture,
        args.material_frame,
        args.misplaced_texture,
        args.profile_direction,
        args.profile_interference,
        args.joint_profiles,
        args.crop_inventory,
        args.material_boundary,
        args.paired_margins,
        args.loose_ends,
        args.single_profile,
        args.profile_erasure,
        args.profile_texture,
        args.profile_photos,
        args.endpoint_search,
        args.endpoint_circle,
        args.gap_context,
        args.item_context,
    )
