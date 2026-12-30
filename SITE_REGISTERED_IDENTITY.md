# Which component belongs here?

Two issues remained after the [pair experiment](SITE_PAIR_DISPLACEMENT.md). The fruit and text labels could be absent or exchanged, and the same fixed outline was used for incompatible variants even when the entire bottle had moved sideways.

The [new stage](normal_parts/site_registered_identity.py) uses the common rectangles found by the [part comparison](SITE_PART_VOTE.md). It requires two regions and more than one healthy appearance group. We estimate the direction between the regions, then align photos perpendicular to it by matching edges to the median training view. On bottles this corrected shifts of up to nine pixels on a 128-pixel grid.

## Learning identity from position

A small classifier sees texture samples taken from the two regions and the space between them. The location supplies the training label. We do not give the classifier names for the components. Each region must be recognized correctly on every healthy training and validation photo, and the training examples from the middle must also be recognized. Only bottles qualified.

A reciprocal exchange flags both regions. A region that resembles the space between components must also have less than half the weakest healthy texture strength before we mark it as missing. We expand the common regions by one eighth of their median width, rounded to the nearest pixel. The direct comparison uses the texture threshold alone.

For a strong disagreement between a component and the surrounding scene we recompute the variation between healthy appearance groups after alignment. We translate that outline back to the observed product. A large change outside the varying region can make a scene prediction unreliable. If the peak exterior difference exceeds the healthy maximum, we preserve the earlier local prediction instead. This restored one damaged bottle that the unrestricted replacement missed in each run. These decisions were informed by benchmark errors.

## Results

Pairs show seeds 42 and 7. Scores are Dice percentages. The same test photographs were used at both seeds.

| Bottle policy | Logical | Structural | Combined |
|---|---:|---:|---:|
| Previous | 66.961 / 66.664 | 47.450 / 53.573 | 64.241 / 64.626 |
| Texture threshold | 70.858 / 70.560 | 47.450 / 53.573 | 67.649 / 67.955 |
| Learned identities and texture | 72.866 / 72.437 | 47.450 / 53.573 | 69.425 / 69.583 |
| Registered variant outline | 73.549 / 73.167 | 53.316 / 55.276 | 70.092 / 70.058 |
| Identities and registered variant | 79.154 / 78.649 | 53.316 / 55.276 | 74.866 / 74.709 |
| Also require expected identities for variant warnings | 79.032 / 78.529 | 53.316 / 55.276 | 74.770 / 74.615 |
| Identities and registered variant with exterior check | 78.780 / 78.326 | 55.887 / 57.847 | 75.069 / 74.949 |

The exterior check gave the highest pooled combined score in both runs. It slightly reduced logical Dice relative to the unrestricted combination. Mean logical Dice per defective bottle rose from 56.152 / 57.097% to 66.636 / 67.623%. No photo gained or lost all correct overlap and healthy alarms were unchanged. This improves the outlines on existing detections. No new product-level target passed.

## Reproduction

The final column uses the exterior check.

```bash
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .artifacts/vision/bin/python -u -m normal_parts.site_inventory_route --identity ~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{splicing_connectors,pushpins}
```

We applied the new stage to all five collections using in-memory grids and the prior per-photo counts. A fresh end-to-end evaluation of the only qualifying product, juice bottles, reproduced the reported scores and overlap counts at both seeds.
