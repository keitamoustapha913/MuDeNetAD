"""Look for small surface defects relative to a learned material or instance."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch

from .component_surface import ComponentSurface
from .conditional_texture import ConditionalTexture
from .discontinuity import SurfaceNet
from .patch_origin import appearances
from .region_contact import RegionContact, resize


def objects(inv, image, row):
    kinds, _ = inv.net.identify(appearances(image, row, inv.radius)[None])
    points = np.column_stack((row[:-1, :2], np.full(len(row) - 1, inv.radius)))
    return points, kinds[0]


def fit_instances(scan, train, val, seed):
    inv = scan.inventory
    if inv is None:
        return None
    samples = []
    kinds = []
    for im in train:
        row = np.column_stack(scan.detector.locate(im))
        points, labels = objects(inv, im, row)
        if np.array_equal(
            np.bincount(labels, minlength=len(inv.net.expected)), inv.net.expected
        ):
            samples.append((im, points))
            kinds.append(labels)
    if not samples or len(inv.net.expected) < 2:
        return None
    model = ComponentSurface.learn(samples, np.stack(kinds), seed)

    def observations():
        for im in val:
            row = np.column_stack(scan.detector.locate(im))
            yield from model.fields(im, *objects(inv, im, row))

    model.calibrate(observations())
    return model


def augment(image, context):
    return np.dstack((image, context))


@dataclass
class MaterialSurface:
    model: SurfaceNet
    context: np.ndarray
    limits: np.ndarray

    @classmethod
    def learn(cls, origin, train, val, seed):
        labels = resize(origin.labels, train.shape[1:3])
        context = np.eye(len(origin.codes), dtype="uint8")[labels] * 255
        data = np.concatenate(
            (train, np.broadcast_to(context, (len(train), *context.shape))), axis=3
        )
        model = SurfaceNet.learn(data, seed, steps=1000)
        obj = cls(model, context, np.zeros(context.shape[-1]))
        obj.limits = np.max([obj.peaks(obj.raw(im)) for im in val], axis=0)
        return obj

    def raw(self, image):
        return cv.blur(self.model.raw(augment(image, self.context)), (5, 5))

    def peaks(self, raw):
        return np.array(
            [
                raw[m > 0].max(initial=-np.inf)
                for m in self.context[::2, ::2].transpose(2, 0, 1)
            ]
        )

    def masks(self, image):
        raw = self.raw(image)
        regions = self.context[::2, ::2].argmax(2)

        def select(limit):
            peaks = raw > limit
            _, labels = cv.connectedComponents(np.uint8(raw > limit - 2))
            near = cv.distanceTransform(np.uint8(~peaks), cv.DIST_L2, 5) <= 10
            return (
                resize(
                    np.isin(labels, np.unique(labels[peaks])) & near, image.shape[:2]
                )
                > 0
            )

        return select(self.limits.max()), select(self.limits[regions])


@dataclass
class RegionDamage:
    prior: RegionContact
    material: MaterialSurface | None = None
    component: ComponentSurface | None = None
    texture: ConditionalTexture | None = None

    @property
    def scan(self):
        return self.prior.scan

    @classmethod
    def learn(cls, train, val, seed=42):
        obj = cls(RegionContact.learn(train, val, seed))
        if obj.prior.contact is None:
            return obj
        scan = obj.scan
        with torch.random.fork_rng(devices=[]):
            obj.material = MaterialSurface.learn(scan.origin, train, val, seed)
            obj.component = fit_instances(scan, train, val, seed)
            obj.texture = ConditionalTexture.learn(train, seed)
            obj.texture.calibrate(val)
        return obj

    def masks(self, image):
        controls = self.prior.masks(image, supported=True)
        before = controls["joined"]
        supported = controls["guarded"]
        outputs = dict.fromkeys(
            ("prior", "global", "material", "component", "texture", "joined"), before
        )
        outputs["supported"] = supported
        outputs["full"] = supported
        if before.any() and not supported.any():
            outputs["full"] = self.fallback(image, supported)["joined"]
        if before.any() or self.material is None:
            return outputs
        recovered = self.fallback(image, before)
        outputs.update(recovered)
        outputs["full"] = recovered["joined"]
        return outputs

    def fallback(self, image, before):
        outputs = {"joined": before, "component": before}
        outputs["global"], outputs["material"] = self.material.masks(image)
        if self.component is not None:
            scan = self.scan
            row = np.column_stack(scan.detector.locate(image))
            fields = self.component.fields(image, *objects(scan.inventory, image, row))
            outputs["component"] = self.component.project(fields, before.shape) > 0
        outputs["texture"] = self.texture.predict(image) > 0
        for key in ("material", "component", "texture"):
            if outputs[key].any():
                outputs["joined"] = outputs[key]
                break
        return outputs

    def predict(self, image):
        return self.masks(image)["full"]
