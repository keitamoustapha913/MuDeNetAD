# Learning which colors should occur together

A compartment can be full of familiar food and still have the wrong contents. In breakfast boxes 005 and 006, slices are visible where a mixture of slices and nuts is expected. The [previous detector](SITE_DEPRESSION.md) left both photos blank at seed 42. The second run already found both.

## Two learning tasks

The [material network](normal_parts/site_material_codes.py) learns which patches repeatedly occupy similar positions across healthy photos. Its average predictions supply candidate regions. No product names or compartment coordinates enter the model.

The [mixture network](normal_parts/site_material_mixture.py) looks inside each region. It receives the hue of a sampled pixel as a point on a circle so reds near either end of the hue scale stay close together. It learns to assign a color to one of four outputs. The loss rewards confident assignments and a diverse mixture of outputs in each healthy photo. A single output for every pixel would give the network no information about what is missing.

The four outputs are a capacity choice. Some can stay unused, and several can describe the same ingredient. The network has no labels telling it that an almond exists.

For each photo, we average the output probabilities using the first network's confidence that a pixel belongs to the material. We ignore groups whose share falls below 2% in any healthy training or validation photo. A warning requires less than half the smallest healthy share. These two criteria and the adaptive outline come from the [earlier hue check](SITE_MATERIAL_PRESENCE.md). That method searched for shortages across sorted hue values. It also found the two examples. This experiment tests whether a learned representation can recover them.

## Why weight the pixels?

A fixed region includes pieces of neighboring material as the food shifts. We held the networks fixed and compared equal weighting to weighting by predicted material membership. The figures below show the share assigned to one color group in the affected region at seed 42.

| Measurement | Equal weights | Learned weights |
|---|---:|---:|
| Minimum healthy share | 6.65% | 7.31% |
| Warning threshold | 3.33% | 3.66% |
| Photo 005 | 3.51% | 3.21% |
| Photo 006 | 2.08% | 2.17% |

Only the weighted method flagged both cases at this cutoff. Removing all samples assigned to an output on healthy validation images left almost zero probability for that output. Using the midpoint between this residual and the healthy minimum gave almost the same threshold as halving the minimum. We retained the simpler rule.

## Localization

The warning follows the predicted material within three feature cells of its usual region. We only fill empty predictions. This highlights the compartment affected by a shortage. The missing ingredient has no visible outline of its own.

| Photo | Predicted pixels | Annotated pixels | Overlap | Dice |
|---|---:|---:|---:|---:|
| 005 | 42,332 | 46,250 | 41,235 | 93.10% |
| 006 | 39,689 | 40,299 | 38,507 | 96.28% |

A second fit from the source images reproduced these counts. At seed 42, the number of logical breakfast boxes with overlap rose from 80 to 82 of 83. Pooled logical Dice rose from 88.265% to 89.174% and mean logical Dice per photo from 84.018% to 86.300%. Seed 7 stayed at 80 of 83 and 89.391% pooled logical Dice.

We tried multiple output counts and feature choices during development. These are retrospective results. The gain comes from two known examples in one run.

## Five-product replay

We fitted the same review separately on the normal photographs for all five products. Across both seeds it proposed 82 masks on breakfast boxes, 34 on bottles, 26 on connectors and none on screw bags or pushpins. The material discovery step found no suitable pushpin regions. Fitting the check everywhere does not establish that it solves every product.

We reused earlier per-photo counts for the incoming predictions and compared every row before and after the review. Only the two seed 42 predictions above changed. All 1,568 annotated pixel counts stayed identical. Both runs still pass all 15 pooled targets, with no alarms on the 575 healthy photos.

| Dice (%) | Seed 42 | Seed 7 |
|---|---:|---:|
| Pooled logical | 90.031 | 89.773 |
| Pooled structural | 87.329 | 86.466 |
| Pooled combined | 89.762 | 89.440 |
| Mean logical per defective photo | 81.340 | 80.957 |
| Mean structural per damaged photo | 66.054 | 65.281 |
| Mean combined per defective photo | 74.690 | 74.137 |

At seed 42, 19,145,494 predicted logical pixels overlapped the annotations. Direct calculation gives 2 × 19,145,494 / (21,068,255 + 21,462,437) = 90.0314%. Three logical and 68 structural cases remained complete misses. At seed 7, six logical and 71 structural cases remained complete misses.

## Rotation diagnostic

We rotated every breakfast-box training, validation and test photo clockwise by 90 degrees, refitted both networks and turned the output masks back. The standalone review recovered 005 and 006 at 89.52% and 90.94% Dice at seed 42. At seed 7 it proposed neither mask, although it proposed both before rotation. Neither rotated run flagged a healthy photo. This diagnostic tests sensitivity to orientation on familiar photos. It does not measure the performance of the full rotated detector.

## Reproduction

Set the [five dataset roots](SITE_SWAP_INVENTORY.md#reproduction) and run

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m normal_parts.site_set_completion_check --material-mixture "${roots[@]}"
python -m normal_parts.site_material_mixture_check "${roots[1]}"
python -m normal_parts.site_material_mixture_check "${roots[1]}" --uniform
python -m normal_parts.site_material_mixture_check "${roots[1]}" --rotate
python -m unittest discover -s tests -p 'test_site*.py' -q
```

The standalone commands print seed, defect type, image number, predicted area, annotated area, overlap and Dice percentage for every proposal. They include proposals suppressed by existing warnings in the complete pipeline. Use `--depression` for the preceding configuration.
