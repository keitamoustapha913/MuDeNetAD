# Distinguishing a changed icon, a rotated label and discolored liquid

The [previous standalone system](SITE_REGION_DEPARTURES.md) sometimes marked 16,851 pixels when only about 1,300 pixels of a label were affected. It could also miss most of a gradual change in liquid color. The new option extends the appearance-group branch and uses the same discovered components and normal training photos.

## What changed

1. **Check the frame separately.** The [frame model](normal_parts/site_frame_pose.py) aligns normal patches and takes their median edge pattern. It masks out the central artwork. If the artwork cannot be matched, it checks the surrounding pattern at four orientations. A recognizable upright frame supports a warning confined to the region that varies across normal appearance groups. A turned frame supports a warning over the component. A missing frame retains the original warning. If the artwork matches but is displaced within the frame, we include its expected and observed positions. Matches at the edge of the search window are unreliable and cannot trigger this displacement check.
2. **Learn extended changes.** The [scene network](normal_parts/site_scene_blend.py) estimates each normal appearance group outside the moving parts. It learns from normal color differences and simulated shifts toward another group, using nearby visible pixels for context. It can expand an existing warning if the component and the scene agree on the group, enough pixels have strong scores and the new outline covers more than half of the previous warning. We tested the review without the next step. Frame and blend checks alone reached 81.594% and 81.462% structural Dice before the final color review.
3. **Look for small deviations.** The [local comparison](normal_parts/site_part_deviation.py) learns the normal range of brightness and color differences at each pixel. It measures moving components in their own coordinates and the rest of the scene in registered image coordinates. An unusual connected region can supply a missing warning. Healthy validation photos calibrate the minimum evidence.

The neural network learns to recognize simulated changes in appearance. The orientation choices, matching criteria, minimum variation, morphology and decision order are engineered. We inspected test errors during development. This experiment measures performance on a familiar benchmark.

## Juice bottle results

Pairs show seeds 42 and 7 on the same 330 photos.

| Metric | Previous | Scene review |
|---|---:|---:|
| Pooled logical Dice | 83.065 / 83.065% | 85.925 / 85.976% |
| Pooled structural Dice | 64.379 / 64.798% | 86.182 / 86.070% |
| Pooled combined Dice | 80.410 / 80.462% | 85.961 / 85.989% |
| Mean structural Dice per damaged photo | 25.620 / 27.213% | 67.806 / 67.787% |
| Complete logical misses out of 142 | 18 / 18 | 0 / 0 |
| Complete structural misses out of 94 | 55 / 52 | 14 / 14 |

Each run changed 93 predictions. No individual Dice score fell and no healthy bottle triggered an alarm. Among the 493,257 annotated structural pixels, the runs overlapped 425,907 and 424,177 pixels. Removing each damaged photo in turn left minimum structural Dice of 85.580% and 85.456%. Small text and label defects still account for many misses.

## Five-product standalone results

| Pooled metric | Seed 42 | Seed 7 |
|---|---:|---:|
| Logical Dice | 88.440% | 88.376% |
| Structural Dice | 84.828% | 83.659% |
| Combined Dice | 88.126% | 87.955% |

Thirteen of 15 product-level targets pass. Structural Dice remains below 85% on screw bags and pushpins. Mean combined Dice per defective photo was 64.471% and 63.763%. The runs missed 43 and 45 of 561 logical cases and 139 and 146 of 432 damaged products. Healthy alarms stayed at 10 and 14 of 575.

## Verification and reproduction

We reloaded the bottle images, rebuilt the aligned component models using the existing discovered group and ran both seeds. The subsequent chromatic check changed no predictions. Repeating the comparison with cached registrations and matches reproduced all predicted, annotated and overlapping pixel counts. We checked reference areas on all 1,568 photos and used a second evaluator to recompute the totals. The other four products retained their previous results. We did not retrain the full pipeline from scratch.

Set the [five dataset roots](SITE_SWAP_INVENTORY.md#reproduction) and run

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m normal_parts.site_set_completion_check --scene-review "${roots[@]}"
python -m unittest discover -s tests -p test_site_scene_review.py -q
python -m unittest discover -s tests -p 'test_site_variant*.py' -q
python -m unittest discover -s tests -p 'test_site*completion*.py' -q
```
