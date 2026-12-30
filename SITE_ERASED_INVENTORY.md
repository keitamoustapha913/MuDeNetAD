# When does a low part count warrant a large warning?

The [length mask model](SITE_LENGTH_MASKS.md) sometimes marked the entire bag when a screw was short. At the second initialization, it also failed to issue a broad warning on five of the 48 large logical annotations. We tested whether a network could learn the difference between a missing component and a component that is still present but shortened.

## Training from normal examples

The [experiment](normal_parts/site_erased_inventory.py) reuses the 223 healthy training bags with clear pairs of different lengths. On each one we erase a whole part, alternating between lengths, and fill the hole from neighboring pixels. A control network learns to distinguish these examples from intact bags.

For the second network we also erase an end of one or both parts. We choose an end along the main axis of each automatically labeled rectangle, remove 15–50% of its projected extent, dilate the hole by three pixels and fill it. These shortened examples belong to the same class as intact bags for the question of whether an entire part is absent. The compact inventory still takes precedence if it has already highlighted a problem.

Both classifiers see 13 measurements from the two predicted length maps, including probability mass, spread, thickness and the fraction in the largest connected region. Each network uses 24 hidden units and 250 updates. We require its logit to exceed both zero and the highest logit on the 60 healthy validation bags. Where it finds no missing part we keep the earlier local coverage warning, if present.

## Separating the outline from the decision

The original broad outline is the expanded convex hull of healthy compact part locations. It cuts off corners where few components appeared in training. For each of its four sides we look for a nearby line with strong brightness changes in the current photo. We weight the gradient votes by proximity to the original side and fall back to the original outline if the new rectangle excludes its center. This assumes a roughly axis-aligned enclosure and uses no supplied corner coordinates. The rule applies only to masks equal to the full learned region.

## Logical localization on 137 defective and 122 healthy bags

Each pair gives seeds 42 and 7. Pooled Dice includes false positives on healthy photos. The per-photo mean gives equal weight to all logical defects.

| Method | Pooled Dice | Mean per photo | Overlaps out of 137 | Healthy alarms out of 122 |
|---|---:|---:|---:|---:|
| Previous connectivity check | 78.235 / 73.368% | 42.596 / 38.870% | 84 / 80 | 5 / 5 |
| Learn from complete erasures | 75.461 / 73.455% | 43.333 / 42.103% | 86 / 89 | 6 / 5 |
| Also train on shortened parts | 79.148 / 75.446% | 43.170 / 41.328% | 85 / 84 | 5 / 5 |
| Previous check with visible edges | 87.863 / 82.627% | 46.189 / 42.138% | 84 / 80 | 5 / 5 |
| Shortening and visible edges | 88.816 / 84.393% | 46.837 / 44.888% | 85 / 84 | 5 / 5 |

Most of the pooled improvement comes from tracing edges. With the same edge rule, the learned check adds 0.953 / 1.766 percentage points and one / four correct overlaps. The last row still misses 52 / 53 logical defects.

For diagnosis we split annotations at 50,000 pixels. This threshold plays no role in inference. The previous check gave broad warnings on 47 / 43 of 48 large logical cases. The new check covers 48 / 47. For the other 89 logical cases, training only on complete erasures gave 7 / 12 overly broad warnings. Shortening reduced these to 2 / 7, compared with 2 / 4 on the previous check. The second run retains substantial uncertainty about short parts.

Across all 341 bags combined Dice rose from 67.332 / 66.044% to 76.183 / 75.261%. Structural Dice fell from 2.368 / 3.908% to 2.120 / 3.161%. Broad warnings remain on 15 / 11 of 82 physically damaged bags. The standalone experiment does not localize physical damage reliably. Only bags passed the prerequisite pair discovery on the five collections. The search, shape measurements, synthetic edits and boundary rule remain engineered. Benchmark feedback informed these comparisons. The [full hybrid evaluation](FIVE_PRODUCT_PROGRESS.md) is unchanged.

## Reproduction

Use the [five dataset roots](SITE_SWAP_INVENTORY.md#reproduction) in the vision environment.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m normal_parts.site_erased_inventory "${roots[@]}"
python -m unittest tests.test_site_erased_inventory tests.test_site_length_masks tests.test_site_contrast_inventory tests.test_peak_set tests.test_site_mobile_material
```

Columns follow the table. The output arrays give pooled Dice, mean Dice, overlaps and healthy alarms in order.

A fresh fit reproduced all reported method scores and counts to the displayed precision at both seeds. Of the 15 / 11 broad structural warnings, 14 / 9 already came from the compact inventory. That branch takes precedence, so changing only the length classifier cannot fix most of these errors.
