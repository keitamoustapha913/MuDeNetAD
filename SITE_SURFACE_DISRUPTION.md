# Finding damage on normally stable surfaces

The [material insert model](SITE_MATERIAL_INSERTS.md) found unfamiliar objects among loose pieces of food. Damage outside those compartments remained difficult. A missing piece along the edge of a box can be almost invisible to a detector examining only the contents.

## One check across five collections

The [surface review](normal_parts/site_surface_disruption.py) receives healthy training and validation images, test images and flags indicating whether an earlier prediction exists. The same code runs for all five collections. It receives no product names, compartment coordinates, annotations or expected object counts.

We learn which edges are normal at each position. We take the strongest brightness gradient across alternating training and validation photos and allow two working pixels of motion in each direction. The complementary healthy photos set the alarm threshold. The score averages the observed gradient divided by the reference gradient plus 20 in a seven-pixel square. We require more than the highest healthy score and more than one.

This split matters. In early trials, two healthy test boxes showed an unexpectedly sharp edge near the same lower opening. Including half of the validation photos in the reference captured more of the normal variation. Holding out half of the training photos for edge calibration also revealed substantial variation in other collections. These choices used development feedback.

## Learning the outline

For each location the detector learns the average color and standard deviation from healthy training photos. It samples 40 × 40 patches in relatively stable areas and draws synthetic lines and ellipses with different colors, sizes and blurred boundaries. Three of every twelve patches remain intact. A convolutional network learns to find the edited pixels using standardized color differences, normal color and normal variability.

At inference, we evaluate the network near strong deviations from normal appearance. The neural probabilities weight the relative edge strength. Because those probabilities cannot exceed one, an image whose unweighted score falls below the threshold cannot generate an alarm. We skip the neural fit when no empty prediction can pass this check. On this benchmark only breakfast boxes needed the fit.

We keep connected neural regions near sufficiently strong edges. The network learns the outline while the edge comparison supplies independent evidence that a surface has changed. The gradient calculation, image alignment assumption, sampling, synthetic shapes and thresholds are engineered.

## Does the network help?

We removed the neural weighting and used all candidate pixels from the same color deviation check. Both methods recovered the same three photos. The network improved the outlines of the two chipped edges. The third prediction covered only part of the foreign material.

| Structural photo | Without network, Dice (%) | Neural Dice (%), seeds 42 / 7 |
|---|---:|---:|
| 001 | 81.48 | 88.42 / 89.81 |
| 002 | 80.96 | 91.41 / 90.89 |
| 010 | 55.00 | 55.35 / 55.00 |
| Mean | 72.48 | 78.40 / 78.57 |

## Matched evaluation

We fitted the new check from the source images of all five products and applied it to the preceding pixel counts. Only the three rows above changed among 1,568 photographs. We checked reference counts and every nonempty prior prediction at both seeds. A second fit from the breakfast-box arrays reproduced the pixel counts on all 275 photos at both seeds.

| Breakfast boxes | Before, seeds 42 / 7 | After, seeds 42 / 7 |
|---|---:|---:|
| Structural overlap out of 90 | 57 / 55 | 60 / 58 |
| Pooled structural Dice (%) | 87.788 / 86.506 | 87.945 / 86.662 |
| Mean structural Dice per damaged photo (%) | 44.984 / 42.399 | 47.597 / 45.017 |
| Pooled combined Dice (%) | 86.238 / 86.754 | 86.274 / 86.790 |
| Mean combined Dice per defective photo (%) | 62.365 / 61.278 | 63.724 / 62.641 |

| Five-product replay | Seed 42 | Seed 7 |
|---|---:|---:|
| Pooled logical Dice (%) | 89.226 | 89.160 |
| Pooled structural Dice (%) | 87.299 | 86.433 |
| Pooled combined Dice (%) | 89.035 | 88.886 |
| Mean combined Dice per defective photo (%) | 72.978 | 72.609 |
| Logical misses out of 561 | 18 | 19 |
| Structural misses out of 432 | 71 | 74 |
| Healthy alarms out of 575 | 0 | 0 |

All 15 pooled targets still pass at both seeds. The results are retrospective. The same rule was evaluated on all products, but improvements were confined to one collection. Small divider cracks still failed the edge check. The experiment does not establish transfer to new products or robustness to camera motion.

## Reproduction

Set the [five dataset roots](SITE_SWAP_INVENTORY.md#reproduction) and run

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m normal_parts.site_set_completion_check --surface-disruption "${roots[@]}"
python -m unittest discover -s tests -p 'test_site*.py' -q
```

Use `--material-inserts` for the preceding configuration.
