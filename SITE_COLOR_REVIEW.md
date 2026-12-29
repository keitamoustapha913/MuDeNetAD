# When a component warning hides a stain

The [repeating surface check](SITE_REPEATED_SURFACE.md) reviewed empty predictions. On some damaged bags the detector had already marked a different area. The existing [patch palette](SITE_PATCH_PALETTE.md) could locate discoloration, but the earlier prediction prevented it from running.

## Decision and controls

We reconsider a nonempty prediction only where normal training found a mobile inventory and recurring elongated parts. Only screw bags qualified in these five collections. We protect large warnings by comparing their area with the sum of the foreground areas in the learned part templates. Each sample represents two grid units along the part and one across it, scaled by the learned radius divided by 20 on each axis. Both runs gave a limit of 5,016.64 image pixels.

The 7- and 17-pixel color averages must both exceed twice their respective calibrated distance limits at the same location. We compare several outlines around this peak. An empty replacement leaves the earlier warning intact. The direct outline retains the connected region above one fifth of the smoothed fine-scale peak. The neural alternatives use the existing networks trained on synthetic changes. The held-out network excludes this product from outline training only. Its color reference still comes from normal photos of this product.

Pairs show seeds 42 and 7. Mean Dice gives each of the 82 damaged bags equal weight.

| Outline | Pooled structural Dice (%) | Mean structural Dice (%) | Complete misses |
|---|---:|---:|---:|
| Incoming | 70.426 / 66.931 | 57.706 / 56.236 | 15 / 15 |
| Shuffled training labels | 70.426 / 66.931 | 57.706 / 56.236 | 15 / 15 |
| Held-out network | 72.272 / 68.298 | 60.906 / 58.662 | 13 / 14 |
| Shared network | 72.214 / 68.682 | 60.817 / 59.361 | 13 / 14 |
| Expanded neural outline | 72.747 / 69.777 | 60.720 / 59.667 | 13 / 14 |
| Direct two-scale check | **73.128 / 69.654** | **61.495 / 59.751** | **13 / 14** |

We retained the direct check for its higher mean in both runs. The expanded network had slightly higher pooled Dice in the second run. The direct check improved 11 and 12 of 13 changed predictions. Photo 053 lost about 12 and 11 points. Photos 048 and 056 regained overlap in the first run and 055 in the second. No logical or healthy counts changed. Strong color alone also occurred on correctly localized bottles and pins, where replacing the outline could discard much of the defect.

The improvement comes from reconsidering an earlier decision. This experiment provides no evidence that a neural outline is necessary. The area protection, multiplier and outline selection are engineered choices informed by benchmark inspection. Generalization and the 85% structural target remain open.

## Reproduction

Use the [five dataset roots](SITE_SWAP_INVENTORY.md#reproduction) in the documented order.

```bash
python -m normal_parts.site_set_route "${roots[@]}" --color-review
python -m unittest discover -s tests -p test_site_color_review.py
```

We replayed the new stage using fitted palettes, inventories and upstream predictions. All six alternatives passed class, reference area and overlap bounds checks across 1,568 photographs per seed. A separate calculation using cached color fields, binary propagation and integer indexing reproduced all 341 bag records in each run. This checks the calculation with existing fits. Fresh end-to-end retraining and blind evaluation remain unverified.

## Remaining errors

Ranking damaged bags by false positive plus false negative pixels reveals two distinct problems. Both runs marked 4,815 pixels on photo 031, covering 855 of 929 annotated pixels. Better boundaries could remove 3,960 false positives. On photo 040 both runs missed all 2,201 annotated pixels while marking more than 1,600 elsewhere. Shrinking those predictions alone cannot recover the defect. Photo 062 also exposes instability across fits, with 3,865 of 5,876 pixels recovered in one run and zero in the other.
