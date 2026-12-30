# Finding a screw tip when the initial direction is unreliable

On logical bags 022 and 037, the first run placed the tip of one screw before the point where its head had been detected. On 037 the second run followed a path across the other screw's head. These measurements produced large warnings in the wrong places.

## Learning direction and length together

The [endpoint search](normal_parts/site_endpoint_search.py) uses 163 healthy training bags with two reliable contour segments each. The same contour groups supply the typical lengths. No defective examples or annotated tips enter the network fit.

For each of 326 training components we sample nine strips through its detected head, spaced three degrees apart and spanning 12 degrees either side of the contour direction. A convolutional network scores every combination of angle and endpoint column. The training target is a soft peak at the contour direction and the typical endpoint of that length group. Nearby angles and columns receive some credit.

At inference, the existing direction network gives an initial direction. The new network looks for the strongest endpoint among the nine nearby angles. We reconsider an existing unresolved warning only if one initial measurement stops at or before its anchor or crosses the other anchor. We require both new lengths to match the reliable partner's length class. We preserve the partner's original axis and replace only the ambiguous one. If the paths still cross an anchor or describe the same segment, we abstain.

A normal bag has two learned length groups. When both components fit the same group, either could be the substituted one. We highlight the interval between the two typical lengths on each axis. That inventory assumption and the decision about when to remeasure are still engineered.

## Controls

Applying the new measurements to every disputed length would have damaged reliable outlines, including bag 040 in the first run. Keeping the original partner axis raised 022 from 60.4% to 73.2% Dice relative to replacing both axes. With the same eligibility checks, the earlier endpoint model using just the direction network's best angle also achieved 73.2% on 022 and 62.1% on 037 in the second run. It did not recover 037 in the first run. These experiments used feedback from benchmark failures.

## Screw bag replay

We refit the endpoint network at seeds 42 and 7, reusing cached upstream detections. Across all 341 bags the new check proposed three replacements on two logical photos. It made no proposal on the 60 healthy validation bags.

| Logical photo | Seed | Previous Dice | New Dice | Predicted pixels | Annotated pixels | Overlap |
|---|---:|---:|---:|---:|---:|---:|
| 022 | 42 | 21.39% | 73.21% | 1,968 | 2,687 | 1,704 |
| 037 | 42 | 21.29% | 66.29% | 2,054 | 2,728 | 1,585 |
| 037 | 7 | 31.78% | 61.50% | 2,036 | 2,728 | 1,465 |

The second run on 022 remained at 33.31%. The detector measured a short segment without triggering either ambiguity condition.

## Five-product replay

We substituted these three changes into the [photo training replay](SITE_PROFILE_PHOTOS.md). Pairs show seeds 42 and 7. These are retrospective estimates pending a fresh evaluation.

| Measure | Previous | With endpoint search |
|---|---:|---:|
| Screw bag logical Dice, pooled | 92.210 / 92.291% | 92.285 / 92.304% |
| Mean logical Dice per affected bag | 80.650 / 82.006% | 81.357 / 82.223% |
| Five-product logical Dice, pooled | 91.584 / 91.523% | 91.609 / 91.527% |
| Five-product combined Dice, pooled | 91.161 / 91.016% | 91.183 / 91.020% |
| Mean combined Dice per defective photo | 76.501 / 76.176% | 76.599 / 76.206% |

Six and five of the 561 logical cases remain below 50% Dice. Physical damage results are unchanged.

## Reproduction

Use the [five dataset roots](SITE_SWAP_INVENTORY.md#reproduction) and compare with `--profile-photos`.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m normal_parts.site_set_completion_check --endpoint-search "${roots[@]}"
python -m unittest discover -s tests -p 'test_site*.py' -q
```

## Normal validation control

Run this without the test set. It uses only training and validation photographs.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m normal_parts.site_endpoint_audit .artifacts/cross/screw_bag
```

Thirty of the 60 healthy validation bags had two sufficiently clear contour references. We supplied the same contour-derived head points to both methods and measured the distance from each predicted tip to its contour endpoint. The single-angle baseline uses the direction network and the earlier endpoint model. Joint search uses the same initial direction and scores nine nearby angles with the new model. Each row covers 60 tips.

| Seed | Method | Median error (px) | 90th percentile (px) | Maximum (px) | Within 18.94 px |
|---|---|---:|---:|---:|---:|
| 42 | Single angle | 6.02 | 27.91 | 87.93 | 50 |
| 42 | Joint search | 5.73 | 19.60 | 86.80 | 52 |
| 7 | Single angle | 5.50 | 15.45 | 87.93 | 55 |
| 7 | Joint search | 5.13 | 19.20 | 84.95 | 53 |

The distance threshold is one learned scale unit, one sixth of the typical shorter length. Joint search came closer on 26 and 28 of 60 tips. Median errors fell slightly, but the 90th percentile moved in opposite directions. This provides no consistent reason to replace single-angle measurement everywhere. The references come from the same contour procedure used for training, and the sample excludes half the validation bags. This control isolates measurement given a starting point. It cannot establish independent tip accuracy, head detection accuracy or defect localization.

### Why retain a direction network?

We scanned all 120 angles at three-degree intervals from the same head points. We compared the raw endpoint score with the sum of that score and the direction network's logit at each angle. We also tested half the direction logit. Pairs below show seeds 42 and 7.

| Search | Median error (px) | Mean error (px) | Maximum error (px) | Within one scale unit |
|---|---:|---:|---:|---:|
| Nine nearby angles | 5.73 / 5.13 | 10.44 / 9.14 | 86.80 / 84.95 | 52 / 53 |
| All angles, endpoint alone | 124.77 / 112.46 | 123.91 / 120.17 | 266.79 / 266.78 | 9 / 9 |
| All angles, equal weights | 4.93 / 5.02 | 11.09 / 9.35 | 155.51 / 155.51 | 55 / 54 |
| All angles, half direction weight | 4.93 / 5.10 | 12.84 / 11.70 | 154.23 / 155.51 | 54 / 54 |

The endpoint model sees only rotations within 12 degrees of the contour direction during training. Its scores transfer poorly to the full circle. Adding direction evidence improves the median compared with local search but increases the worst errors and the mean in both runs. We kept the local search in the detector.

### Training with unrelated directions

The second fit in the audit keeps the five views from −6 to +6 degrees and replaces the other four with random directions at least 15 degrees away. Both training methods use nine views per component, the same healthy images and 250 updates. We tested the same scoring options again.

| Search with distant training negatives | Mean error (px) | 90th percentile (px) | Maximum error (px) | Within one scale unit |
|---|---:|---:|---:|---:|
| Nine nearby angles | 9.72 / 10.21 | 18.54 / 17.98 | 83.10 / 86.80 | 54 / 55 |
| All angles, endpoint alone | 63.40 / 58.46 | 171.12 / 165.74 | 238.84 / 227.05 | 33 / 35 |
| All angles, equal weights | 7.21 / 6.17 | 13.50 / 12.13 | 46.11 / 19.53 | 56 / 58 |
| All angles, half direction weight | 10.66 / 8.15 | 17.94 / 14.40 | 215.20 / 86.80 | 55 / 57 |

Compared with the original full-circle equal-weight search, changing the training views reduced mean error from 11.09 to 7.21 pixels and from 9.35 to 6.17 pixels. Both runs also beat the original local search on mean error. The endpoint network still benefits from separate direction evidence. These choices were explored on the same 30 validation bags. The audit does not use defective images. The new training option is experimental and the five-product detector retains its previous behavior.

## Fresh verification on screw bags

The full `--endpoint-search` run completed its screw bag stage. On all 341 bags it reproduced the replay estimates of 92.285 / 92.304% pooled logical Dice and 81.357 / 82.223% mean logical Dice. All 137 logical photos had overlap at both seeds. Pooled structural Dice was 85.870 / 85.224% with 79 of 82 damaged photos overlapping. Pooled combined Dice reached 92.157 / 92.164% and mean combined Dice was 80.701 / 81.000%. Neither run flagged a healthy bag. This verifies the local endpoint search on bags only. The full-circle search is a separate experiment.

## Complete five-product verification

The fresh `--endpoint-search` command finished successfully on 1,568 photographs. Pairs show seeds 42 and 7. Pooled Dice includes healthy images. The final column weights defective photographs equally.

| Product | Logical Dice | Structural Dice | Combined Dice | Mean combined Dice |
|---|---:|---:|---:|---:|
| Juice bottle | 85.925 / 85.976% | 86.182 / 86.070% | 85.961 / 85.989% | 78.072 / 78.097% |
| Breakfast box | 92.428 / 92.254% | 87.992 / 86.716% | 91.379 / 90.930% | 68.787 / 67.336% |
| Screw bag | 92.285 / 92.304% | 85.870 / 85.224% | 92.157 / 92.164% | 80.701 / 81.000% |
| Splicing connectors | 93.424 / 93.310% | 86.845 / 86.640% | 93.084 / 92.966% | 72.093 / 71.681% |
| Pushpins | 91.854 / 91.480% | 85.745 / 85.466% | 91.751 / 91.380% | 82.266 / 81.505% |
| All five | 91.609 / 91.527% | 87.329 / 86.466% | 91.183 / 91.020% | 76.599 / 76.206% |

All 15 pooled thresholds passed in both runs. The detector overlapped all 561 logical cases and flagged none of the 575 healthy photos. It missed 68 and 71 of 432 damaged products. Mean structural Dice was 66.054 / 65.281%. The overall results reproduce the earlier replay estimates to the reported precision. This is a retrospective hybrid checkpoint. It does not verify the subsequent full-circle, reflection or item-context options.
