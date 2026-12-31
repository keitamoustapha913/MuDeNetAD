# Can one surface classifier work across five products?

The earlier [surface edge check](SHARED_COMPLETION.md#learning-how-edges-change-around-local-damage) only ran on breakfast boxes. Its selector compared two or more candidate regions. On the other four products the discovery network found one recurring region, and the selector discarded it before learning began.

The [shared classifier](normal_parts/shared_edges.py) learns from all six regions, two in breakfast boxes and one in each other product. There is one set of classifier weights per training seed across all products. Each product still needs healthy reference photos for region discovery and score calibration. The classifier receives no product names, region coordinates or defect labels.

## Training and evaluation

1. Set aside every fifth sorted normal training photo before learning regions. Keep the normal validation set separate.
2. Learn which locations change together on the remaining images. Keep all recurring regions returned by the existing discovery procedure, including lone candidates.
3. Draw 768 patches per region and simulate dents or splits. Sample the same locations on both the original and the altered patch. This prevents a different crop boundary or a different location from revealing which class a sample belongs to.
4. Pool the paired examples. Train a small neural classifier to distinguish healthy and altered appearances using color, detail and edge directions at several scales. The features and synthetic edit procedures are engineered.
5. Repeat with each product excluded from classifier fitting. These five separate fits test transfer to products absent from classifier training. Their region discovery and calibration still use normal target photos.

## What the classifier recognized in controlled tests

The [paired comparison](normal_parts/shared_edge_transfer.py) uses 256 new simulated edits per region on validation photos. The table gives balanced accuracy at a score cutoff of zero and the percentage of times an edited point scored higher than its clean counterpart. Locations in the same patch are correlated and may repeat. These are sample counts, not independent defect cases or pixel Dice.

| Region | Trained on all products (%) | Product excluded (%) | Edited point ranked higher with product excluded (%) |
|---|---:|---:|---:|
| Juice bottle | 86.83 / 86.61 | 65.81 / 67.82 | 86.02 / 85.83 |
| Breakfast box, first | 93.38 / 93.53 | 66.55 / 63.79 | 84.30 / 79.10 |
| Breakfast box, second | 90.76 / 91.34 | 53.88 / 53.65 | 75.66 / 76.75 |
| Screw bag | 89.98 / 90.45 | 80.86 / 73.70 | 89.11 / 86.47 |
| Pushpins | 91.23 / 91.54 | 82.03 / 84.73 | 93.39 / 94.37 |
| Splicing connectors | 90.88 / 85.50 | 55.46 / 50.85 | 91.20 / 83.94 |

Pairs show seeds 42 and 7. Both use the same training samples. For connectors at seed 7 the excluded classifier called only 263 of 8,192 clean points healthy. It nevertheless ranked the edited point higher in 6,876 pairs. This suggested that the absolute score shifted on the unseen material.

## Real damage in the test images

The shared network scores a grid at three-pixel intervals. We average positive responses over neighborhoods three and nine cells wide. A proposal follows the connected area above 30% of the peak, clipped to its region. The [evaluation](normal_parts/shared_edges_results.py) compares five policies.

- **Validation** requires a peak above the highest healthy validation peak for that region and scale.
- **Both** also requires it to exceed the maximum on the reserved training photos.
- **Scales** requires both neighborhood sizes to clear both maxima in the same region.
- **Stable** additionally raises each threshold by the difference between the two calibration maxima.
- **Agreement** requires both classifiers to pass the scales check on the same photo. It does not require the proposed outlines to overlap.

For each policy we keep the strongest qualifying peak relative to its cutoff. The following measurements count only predictions by the new stage on the 432 structurally damaged photos. The alarm count covers all 575 healthy photos.

| Shared classifier policy | Damaged photos with overlap | Mean structural Dice (%) | Healthy alarms |
|---|---:|---:|---:|
| Validation | 46 / 36 | 5.73 / 5.26 | 5 / 11 |
| Both | 46 / 36 | 5.73 / 5.24 | 5 / 9 |
| Scales | 32 / 30 | 4.48 / 4.62 | 1 / 1 |
| Stable | 28 / 22 | 4.06 / 3.43 | 0 / 0 |
| Agreement | 26 / 26 | 3.97 / 4.15 | 0 / 0 |

With agreement the two runs each overlapped seven bottles, four boxes, twelve screw bags, zero pushpin trays and three connectors. Every one of those defects already had an earlier prediction. Appending this check or the stable policy added no structural coverage. Replacing the preceding surface classifier lost the three / five breakfast box detections it had recovered. We therefore retain the previous baseline.

These are retrospective development comparisons. A point on a simulated edit is a much easier test than locating an unknown defect in an entire product. The controlled exercise overstates the usefulness of the shared classifier on real images.

## Calibrating on a new product

We ran a separate [calibration test](normal_parts/shared_edge_calibration.py). With the target product excluded from classifier fitting, we generated new edits on the reserved fifth of that product's normal training set. For each region we selected the score cutoff with the most correct decisions on these balanced samples. We evaluated that cutoff on the earlier validation pairs. Independently generated counts at zero matched in every region at both seeds.

| Region | Before calibration (%) | After calibration (%) |
|---|---:|---:|
| Juice bottle | 65.81 / 67.82 | 77.21 / 75.84 |
| Breakfast box, first | 66.55 / 63.79 | 75.05 / 70.17 |
| Breakfast box, second | 53.88 / 53.65 | 66.13 / 66.58 |
| Screw bag | 80.86 / 73.70 | 81.19 / 77.97 |
| Pushpins | 82.03 / 84.73 | 82.94 / 85.74 |
| Splicing connectors | 55.46 / 50.85 | 81.04 / 78.80 |

This improved point classification in all twelve comparisons. The calibration uses examples of the same kinds of simulated damage. Its accuracy cannot be interpreted as real defect localization. The real-image check uses maxima from healthy photos because it searches thousands of points per photo.

We also excluded each evaluated product from classifier training for real-image testing. Requiring both healthy cutoffs on at least one scale found part of 24 / 24 damaged products and raised 24 / 11 healthy alarms. Requiring agreement reduced the alarms to zero while finding only 9 / 9 damaged products. The corresponding runs with all five products in training found 26 / 26. The evidence supports keeping examples of the target material in classifier training.

## Where could the classifier have seen the damage?

The pushpin result exposed a problem before classification. The [coverage check](normal_parts/shared_edge_coverage.py) intersected the original regions with the structural annotations after discovery. Even a perfect classifier restricted to one candidate region per photo could touch only 39 of 81 damaged pushpin trays. The original region covered 28.06% of each image but only 7.89% of the defective pixels.

A freely moving part can pass through an individual location infrequently. We [measured occasional changes](normal_parts/rare_surface.py) by computing the 95th percentile of each location's color difference from its usual color across normal training photos. We ranked locations by this value and selected exactly as many pixels as the original regions covered. We also tested combining the original regions with locations selected by Otsu's threshold on this variability measure.

| Product | Original image area (%) | Damage pixels inside original regions (%) | Damage pixels inside same area ranked by occasional change (%) | Damage pixels inside expanded union (%) |
|---|---:|---:|---:|---:|
| Juice bottle | 38.00 | 99.00 | 93.13 | 99.12 |
| Breakfast box | 64.98 | 99.08 | 98.74 | 99.39 |
| Screw bag | 67.93 | 99.27 | 99.74 | 99.27 |
| Pushpins | 28.06 | 7.89 | 39.67 | 52.50 |
| Splicing connectors | 92.94 | 67.67 | 76.20 | 70.11 |

This table uses the union of original regions, which matters on two breakfast box photos that span both regions. The same-area alternative covered at least one defective pixel on 70 of 81 damaged pushpin trays. The expanded union reached 77 but occupied 56.45% of the image. On connectors the same-area alternative reached 85 of 85 photos, up from 82. The alternative lost coverage on bottles. These measurements describe the area available to inspect. They give no evidence yet of a higher final Dice score with the alternative regions.

## Reproduction

Use the five dataset directories in the order shown. Run with one CPU thread for numerical consistency. The classifier weights depend on the ordering of the pooled training samples.

```bash
roots=("$HOME/Downloads/juice_bottle" .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m normal_parts.shared_edge_transfer "${roots[@]}"
python -m normal_parts.shared_edge_calibration "${roots[@]}"
python -m normal_parts.shared_edge_coverage "${roots[@]}"
python -m normal_parts.rare_surface "${roots[@]}"
python -m normal_parts.shared_edges "${roots[@]}"
python -m normal_parts.shared_edges --exclude "${roots[@]}"
python -m normal_parts.shared_edges_results --standalone "${roots[@]}"
python -m normal_parts.shared_edges_results --exclude --standalone "${roots[@]}"
python -m normal_parts.shared_edges_results --replace "${roots[@]}"
python -m normal_parts.shared_edges_results "${roots[@]}"
python -m unittest tests.test_shared_edges tests.test_surface_coherence tests.test_change_regions
```

The collectors print JSON. The recount uses the tracked [pooled](normal_parts_shared_edges_results.json) and [excluded](normal_parts_shared_edges_excluded.json) observations. The default adds proposals only to empty prior masks. The replacement comparison removes the previous surface edge stage. Both comparisons reuse earlier pixel counts. The standalone comparison uses the real annotations and only the new classifier's observations.
