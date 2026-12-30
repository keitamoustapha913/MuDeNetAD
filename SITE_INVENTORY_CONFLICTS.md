# When the inventory and the visible damage disagree

An inventory detector can mark both screws when a small break is actually on a nearby part. In one run the model marked 12,880 pixels on a bag with a 216-pixel break. None overlapped. The network that looks for broken rims could identify the break, but a previous warning kept it from running.

The optional `--inventory-conflicts` comparison starts from [surplus profiles](SITE_LENGTH_CONTEXT.md#reviewing-an-apparent-extra-part). It reuses the fitted [accounting model](SITE_PAIR_ACCOUNTING.md), including the texture classifier and the neural network trained on simulated breaks. It needs no new labels.

## Comparing the evidence

First check whether two familiar lengths can be located independently at multiple brightness levels. Keep the existing warning if the pair cannot be located or if the warning is larger than the combined area of the expected parts. Also protect large warnings when the compact inventory is uncertain.

1. For a smaller candidate warning we check the rims again. A nonempty, more localized prediction from the simulated damage model can replace the earlier warning. On the example above this marked 178 pixels, including 170 of the damaged pixels.
2. For a warning about the ends of two parts we reconstruct the original tip mask and compare it pixel by pixel with the initial inventory prediction. We require the current area to match as well. If a separate contour measurement finds both expected lengths, we check that neither endpoint is so close to another part that the contour may include that part. With confident compact detections and little unexplained material we can clear the alarm. When unusually much material remains, mark that region instead.
3. For an isolated unexplained patch we expand from the high-confidence pixels through connected regions where the learned foreground probability exceeds one half. A buffer around expected parts limits spillover. We close small gaps before and after restoring image resolution. Extending without a buffer sometimes joined a small defect to tens of thousands of unrelated pixels. A graph cut initialized from the predictions often reduced the mask to a few bright reflections.

The candidate checks use prediction areas only. The scorer alone uses the annotated areas and intersections. Equal areas after intermediate reviews do not guarantee that the same pixels survived. The comparison order, buffers and confidence rules are engineered. Test errors informed development.

## Reproduction

```bash
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m normal_parts.site_inventory_route --inventory-conflicts .artifacts/cross/screw_bag
```

## Results on 341 screw bags

Pairs give training seeds 42 and 7. Structural Dice includes warnings on healthy products. The mean gives each of the 82 damaged bags equal weight.

| Stage | Structural Dice (%) | Mean Dice per damaged photo (%) | Physical hits | Healthy alarms |
|---|---:|---:|---:|---:|
| Surplus profiles | 69.883 / 65.411 | 54.708 / 53.785 | 65 / 62 | 2 / 0 |
| Broken rim | 70.180 / 68.806 | 55.568 / 55.160 | 65 / 63 | 2 / 0 |
| Independent pair | 70.884 / 70.944 | 55.568 / 56.043 | 65 / 64 | 1 / 0 |
| Connected material | 71.843 / 72.046 | 56.250 / 56.827 | 65 / 64 | 1 / 0 |

Logical Dice reached 94.816 / 91.007% and combined Dice reached 94.367 / 90.648%. The number of logical hits stayed at 117 / 109 of 137. Some smaller masks lost true pixels. For example, on damaged bag 028 the first run reduced the predicted area from 930 to 410 pixels and retained 335 of the original 437 overlapping pixels.

## Learning which end is missing

The optional `--end-roles` experiment adds a review when only one expected length has at least three contour observations within 6% of its usual size. We compare the remaining candidate to the other learned length. We protect existing small predictions up to the area of a square whose side is the estimated attachment length.

The [endpoint detector](SITE_BARE_ENDS.md) learns from 332 aligned normal spans and 1,034 proposals that look short on normal images. It scores whether both ends of a shortened span look like free tips. Two nearby proposals must agree and their score must exceed zero and the strongest agreement in normal validation. This detector alone leaves two possible locations.

We also train a small neural network on the ends of the same normal spans. The provisional orientation comes from the wider end of the aligned normal contour. The network learns to tell the two roles apart using brightness, reflections and texture near each endpoint. If it recognizes an attached end, we extend the opposite end to the expected length. If neither looks attached, we keep both possible regions. This fallback can mark a second, incorrect location. Component proportions, sampling windows, confidence rules and the two-length assumption are still engineered.

| Endpoint comparison | Logical Dice (%) | Structural Dice (%) | Combined Dice (%) | Mean combined Dice per defective photo (%) |
|---|---:|---:|---:|---:|
| Incoming | 94.816 / 91.007 | 71.843 / 72.046 | 94.367 / 90.648 | 65.273 / 61.551 |
| Mark both possible ends | 94.802 / 91.858 | 72.569 / 72.790 | 94.357 / 91.484 | 66.891 / 63.431 |
| Use learned roles | 94.846 / 91.903 | 72.958 / 73.170 | 94.411 / 91.537 | 67.603 / 64.130 |

Both endpoint variants changed ten predictions in each run. They recovered four logical cases per seed and three / four physical cases. The directional classifier improved outline precision on aggregate without changing the number of hits. Mean structural Dice reached 58.838 / 59.693%. Fourteen damaged bags still had no overlap in each run.

The full command above refitted the inventory and reproduced the conflict comparison at both seeds. We separately refitted the endpoint models from normal images, reloaded all 341 test photos, and replayed the endpoint comparison using the preceding counts. Replace `--inventory-conflicts` with `--end-roles` to run both stages together.
