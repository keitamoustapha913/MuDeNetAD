# Learning foreign material from synthetic inserts

After the [item surface comparison](SITE_ITEM_DEPTH.md), 43 of 90 damaged breakfast boxes still had no correctly highlighted pixels. Several contained unfamiliar objects among loose pieces of food. A normal piece can move anywhere inside its compartment, so comparing the same pixel across boxes gives an unreliable description of what belongs there.

## Training

The [new model](normal_parts/site_material_inserts.py) uses the existing compartment discovery. In the regional branch, it examines compartments where the inventory estimator found no stable collection of repeated interiors. On this benchmark it selected the mixed food region of the breakfast box. It receives no product names, manually labeled components or fixed compartment coordinates.

We train a small convolutional network on patches from healthy training photographs. Three patches in each batch of twelve remain intact. For the other nine we insert an ellipse with random orientation, size, color, texture, opacity and blur. The original ellipse supplies a pixel label. We train for 500 batches using weighted binary cross entropy. The network receives the patch colors, their difference from the local average and the position relative to the discovered region. Dilated convolutions let it inspect nearby texture as well as the candidate pixels.

The detector measures its average prediction at each location on the original healthy training images. We smooth that map and divide each score by one plus 20 times the local average. This reduces the influence of locations where healthy material often resembles the synthetic changes.

We sum adjusted scores above 0.5 in connected regions, excluding a four-pixel margin on the working grid. To raise an alarm, a region must exceed the strongest healthy training and validation response. We extend its outline through connected pixels above 0.25, including nearby boundary pixels. Only empty predictions can change.

## What mattered

With a four-pixel margin and a 0.5 detection threshold, the prototype without position features or local calibration raised a healthy alarm at seed 42. At seed 7 it recovered no missed cases. Adding position features alone recovered eight cases at seed 42, but the second seed still raised a healthy alarm and recovered just two cases. Local calibration made both seeds useful.

These comparisons reflect development on the benchmark. We examined multiple thresholds, margins, normalization strengths and ways of estimating uncertainty. At seed 7 the strongest healthy test response was about 89.5 against a limit of 90.0. The small margin makes the absence of false alarms particularly uncertain on new images.

## Breakfast-box results

A fresh fit of the item surface and material insert reviews from the source images reproduced the prototype pixel counts for all 275 boxes at both seeds. All prior nonempty predictions retained their counts. Dice on the new detections ranged from 32.7% to 93.1% across seeds.

| Measure | Before, seeds 42 / 7 | After, seeds 42 / 7 |
|---|---:|---:|
| Damaged photos with overlap out of 90 | 47 / 47 | 57 / 55 |
| Healthy alarms out of 102 | 0 / 0 | 0 / 0 |
| Pooled logical Dice (%) | 85.783 / 86.828 | 85.783 / 86.828 |
| Pooled structural Dice (%) | 87.335 / 86.182 | 87.788 / 86.506 |
| Mean structural Dice per damaged photo (%) | 36.923 / 36.421 | 44.984 / 42.399 |
| Pooled combined Dice (%) | 86.134 / 86.680 | 86.238 / 86.754 |
| Mean combined Dice per defective photo (%) | 58.172 / 58.169 | 62.365 / 61.278 |

Both seeds recovered structural photos 026, 029, 032, 033, 039, 041 and 043. Seed 42 also recovered 011, 012 and 025. Seed 7 also recovered 028. Across these new predictions, 13,223 of 15,482 predicted pixels overlapped annotations at seed 42 and 11,149 of 14,984 at seed 7.

## Five-product replay

Only breakfast boxes used the regional branch. We reused the preceding counts for the other four products and checked the reference pixel counts across all 1,568 images. All 15 pooled targets still pass at both seeds.

| Measure | Seed 42 | Seed 7 |
|---|---:|---:|
| Pooled logical Dice (%) | 89.226 | 89.160 |
| Pooled structural Dice (%) | 87.203 | 86.337 |
| Pooled combined Dice (%) | 89.026 | 88.877 |
| Mean combined Dice per defective photo (%) | 72.741 | 72.372 |
| Logical misses out of 561 | 18 | 19 |
| Structural misses out of 432 | 74 | 77 |
| Healthy alarms out of 575 | 0 | 0 |

The model learned localized responses from synthetic edits, but routing, edit generation and calibration remain engineered. The two seeds share the same test images. Generalization to unseen products remains unverified.

A subsequent fresh five-product run of `--material-inserts` reproduced every aggregate in this table at both seeds. This verifies the material-insertion configuration only. Later reviews are evaluated separately.

## Reproduction

Set the [five dataset roots](SITE_SWAP_INVENTORY.md#reproduction) and run

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m normal_parts.site_set_completion_check --material-inserts "${roots[@]}"
python -m unittest discover -s tests -p 'test_site*.py' -q
```

Use `--item-depth` for the preceding configuration.
