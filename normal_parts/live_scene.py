"""Combine shortages within learned regions with changes to the whole layout."""

from dataclasses import dataclass

import numpy as np

from . import mixture_shortage, scene_extent
from .area_landmarks import thumbnail
from .data import load_normals
from .layout_decoder import upgrade
from .live_composition import Composition
from .live_grid import Grid
from .live_inventory import Inventory, learn
from .live_mobile import MobileReview
from .mark_frame import rotate
from .scene_lighting import Lighting
from .scene_orientation import SceneOrientation


@dataclass
class Scene:
    inventory: Inventory
    shortage: object
    extent: tuple | None
    grid: Grid | None = None
    mobile_review: MobileReview | None = None
    composition: Composition | None = None
    lighting: Lighting | None = None
    orientation: SceneOrientation | None = None

    @classmethod
    def fit(cls, root, inventory, seed):
        def images(split):
            return np.stack(
                [thumbnail(im) for im in load_normals(root / split / "good")]
            )

        return cls(
            inventory,
            mixture_shortage.inspector(root, seed),
            scene_extent.learn(images("train"), images("validation"), seed),
        )

    def predict(self, image):
        turns = 0
        if self.orientation is not None:
            image, turns = self.orientation.align(image)
        if self.lighting is not None:
            image = self.lighting(image)
        mask = self.shortage(image, self.inventory.predict(image))
        if self.extent is not None:
            (_, high, empty), score = self.extent
            _, logit, amount = score(thumbnail(image)[None])[0]
            if logit > high or (amount < empty and mask.sum() < mask.size / 2):
                mask = np.ones_like(mask)
        if self.mobile_review is not None:
            mask = self.mobile_review.predict(image, mask)
        if self.grid is not None:
            mask = self.grid.predict(image, mask)
        if self.composition is not None:
            mask = self.composition.predict(image, mask)
        return rotate(mask, -turns)


def fit_scenes(
    roots,
    seed,
    *,
    _inventories=None,
    recheck=True,
    lighting=False,
    orientation=True,
    composition=True,
    decoder=True,
    lengths=True,
    surfaces=True,
    texture=True,
    radial=True,
    compact=True,
    outlines=True,
    context=True,
    relationships=True,
    final_review=True,
    learned_path=True,
    intrusions=True,
    attachments=True,
    path_scratches=True,
    material_inserts=True,
    material_marks=True,
    repeated_error=True,
    mark_context=True,
    mark_mining=True,
    wide_marks=True,
    mark_outlines=True,
    revisit_marks=True,
    mixture_footprints=True,
    shared_coverage=True,
    interior_confidence=True,
    aligned_marks=False,
    scratch_context=True,
    insert_context=True,
    trace_extent=True,
    span_context=True,
    glints=True,
    shade=True,
    exposure=True,
    chroma=True,
    learned_glints="contrast",
    gaps=True,
    landmarks=True,
    shading=True,
    border_refinement=True,
    edge_detail=True,
    surface_palette=True,
    material_outlines=True,
    pose_counts=True,
    exchanges=True,
    offsets=True,
    calibrated_exchange=True,
    overlays=True,
    breaks=True,
    interiors=True,
    learned_depth=True,
    surplus=True,
    support=True,
    adaptive=True,
    relabel=True,
    shorter=True,
    origin=True,
    cores=True,
    learned_cores=True,
):
    if lighting not in (True, False, "adaptive"):
        raise ValueError("Unknown lighting mode")
    roots = list(roots)
    inventories = learn(roots, seed) if _inventories is None else _inventories
    models = [
        Scene.fit(root, inventory, seed)
        for root, inventory in zip(roots, inventories, strict=True)
    ]
    for root, scene in zip(roots, models, strict=True):
        if recheck and scene.inventory.mobile is not None:
            scene.mobile_review = MobileReview.fit(
                load_normals(root / "train/good"),
                load_normals(root / "validation/good"),
                scene.inventory.mobile,
                seed,
            )
        scene.grid = Grid.learn(root, seed)
        if composition or lighting or orientation:
            train = load_normals(root / "train/good")
        if orientation:
            scene.orientation = SceneOrientation.fit(train)
        if composition or lighting:
            valid = load_normals(root / "validation/good")
            if lighting:
                scene.lighting = (
                    Lighting.select(train, valid, seed)[0]
                    if lighting == "adaptive"
                    else Lighting.fit(train, valid, seed)
                )
        if composition:
            if decoder and scene.inventory.layout is not None:
                scene.inventory.layout = upgrade(scene.inventory.layout, valid, seed)
            scene.composition = Composition.fit(
                train,
                valid,
                seed,
                lengths=lengths,
                surfaces=surfaces,
                texture=texture,
                radial=radial,
                compact=compact,
                outlines=outlines,
                context=context,
                relationships=relationships,
                final_review=final_review,
                learned_path=learned_path,
                intrusions=intrusions,
                attachments=attachments,
                path_scratches=path_scratches,
                material_inserts=material_inserts,
                material_marks=material_marks,
                repeated_error=repeated_error,
                mark_context=mark_context,
                mark_mining=mark_mining,
                wide_marks=wide_marks,
                mark_outlines=mark_outlines,
                revisit_marks=revisit_marks,
                mixture_footprints=mixture_footprints,
                shared_coverage=shared_coverage,
                interior_confidence=interior_confidence,
                aligned_marks=aligned_marks,
                scratch_context=scratch_context,
                insert_context=insert_context,
                trace_extent=trace_extent,
                span_context=span_context,
                glints=glints,
                shade=shade,
                exposure=exposure,
                chroma=chroma,
                learned_glints=learned_glints,
                gaps=gaps,
                landmarks=landmarks,
                shading=shading,
                border_refinement=border_refinement,
                edge_detail=edge_detail,
                surface_palette=surface_palette,
                material_outlines=material_outlines,
                pose_counts=pose_counts,
                exchanges=exchanges,
                offsets=offsets,
                calibrated_exchange=calibrated_exchange,
                overlays=overlays,
                breaks=breaks,
                interiors=interiors,
                learned_depth=learned_depth,
                surplus=surplus,
                support=support,
                adaptive=adaptive,
                relabel=relabel,
                shorter=shorter,
                origin=origin,
                cores=cores,
                learned_cores=learned_cores,
                inventory=scene.inventory.mobile,
            )
    return models
