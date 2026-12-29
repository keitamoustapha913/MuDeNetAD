# Checking uncertain lengths against normal photographs

All ten healthy screw-bag alarms in each run could be traced to length warnings. A single estimate can end at a reflection or continue into another part. In one healthy photo, the endpoint model measured 101 and 87 samples against expected lengths of 57 and 85. Independent outlines still supported both normal lengths across eight and eleven brightness thresholds. Endpoint samples and image pixels have different scales.

## Learning the check

The detector discovers two recurring lengths from normal training photos. For each requested length it measures the best agreement with an elongated outline at each of 18 brightness thresholds. A small neural network learns to distinguish profiles for recurring lengths from profiles for randomly displaced lengths in the same photos. Each training photo supplies both types of query. The network receives neither the product name nor the queried length.

A warning qualifies when the initial compact inventory was clear, the current predicted area still matches the length warning, the warning does not cover the whole enclosure, and there is no confident third detection. Equal area is a proxy for an unchanged mask. We preserve duplicate warnings when both endpoint estimates fall inside familiar ranges. Without this guard, normal-looking contours also cleared genuine logical defects. If either estimate falls outside those ranges and both normal lengths score at least 0.9, we clear the warning and check for local color damage using the existing shared patch classifier.

## Results on 341 screw bags

Each pair shows seeds 42 and 7. Dice is pooled and includes false alarms on healthy bags.

| Check | Healthy alarms of 122 | Structural misses of 82 | Structural Dice (%) |
|---|---:|---:|---:|
| Incoming predictions | 10 / 10 | 26 / 26 | 58.853 / 54.726 |
| Require three thresholds per length | 3 / 4 | 27 / 28 | 60.907 / 56.694 |
| Shuffle training labels | 10 / 10 | 26 / 26 | 58.853 / 54.726 |
| Learned confirmation | 3 / 4 | 26 / 26 | 60.902 / 56.641 |
| Recheck local color | 3 / 4 | 25 / 25 | 61.004 / 56.935 |

Counting thresholds cleared the same number of healthy alarms but lost real damage. The learned check preserved all previous overlaps. Rechecking color recovered one different damaged bag in each run. The recovered regions covered 588 of 588 annotated pixels and 588 of 642 respectively, with 1,494 and 756 predicted pixels. The first outline is too large. No prediction on a logically defective bag changed. Removing healthy false positives raised logical Dice to 95.313 / 95.097%.

Only screw bags qualified. Across all five products the experiment still passes 13 of 15 pooled targets. This is a retrospective experiment. Benchmark feedback informed the guard and cutoff. A high score can reflect unrelated contours at different positions. The check does not establish that the components themselves are intact.

## Reproduction

Use the [five dataset roots](SITE_SWAP_INVENTORY.md#reproduction) in the documented order.

```bash
python -m normal_parts.site_set_route "${roots[@]}" --span-confirmation
python -m unittest discover -s tests -p test_site_span_confirmation.py
```

The audit reused upstream models and predictions, refit the verifier from normal photos and checked all five methods against annotation areas, classes and overlap bounds for 1,568 photos per seed. It was not a fresh training run of every upstream model.

Recomputing the upstream length warnings produced identical rows for both seeds. A second fit and evaluation of the new stage reproduced every comparison row. All 1,629 site tests passed.
