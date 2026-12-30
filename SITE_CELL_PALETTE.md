# Why did the detector flag healthy trays?

The [previous detector](SITE_VARIANT_ENVELOPE.md) flagged 30 / 32 of 138 healthy pushpin trays. In the first run, structural warnings on damaged trays included 301,851 incorrect pixels and 7,484 correct ones. Many of the earlier regional warnings appeared even when every learned compartment contained the expected amount of material. Simply dropping these warnings lost some real defects, including missing dividers.

## Separating three questions

The [repeated compartment review](normal_parts/site_cell_palette.py) requires a rectangular partition with neighbors along both axes. It checks that the largest median foreground amount is at most 1.5 times the smallest. Each training and validation compartment must contain between half and 1.5 times its own typical amount. The same qualification ran on all five products. Only pushpins qualified.

1. **Is the inventory wrong?** Keep the incoming prediction when the existing foreground network detects a shortage or surplus. Otherwise clear unsupported regional warnings. This alone missed all 13 missing-divider images.
2. **Is a partition missing?** Use the [divider reconstruction network](SITE_DIVIDER_CONTEXT.md) with the current learned regions. It learns to predict hidden boundary profiles from neighboring boundaries. Review edges below 85% of their weakest healthy strength. All 13 missing-divider images regained overlap in each run.
3. **Is there a local change in appearance?** At native resolution, group each color channel into 64 bins. Measure the distance to the closest bin observed at least twice in healthy training data. Compare local averages over three and seven pixels. Keep connected regions around peaks exceeding 1.5 times the highest normal validation peak. The fine and wide outlines use 15% and 5% of the image peak respectively. A surplus keeps priority over color changes.

The final policy prefers a fine outline for a strong peak over four times the alarm threshold when its area is smaller than the typical foreground amount scaled to native resolution. For a shortage, the model checks whether a quarter of the typical mass remains in that compartment. If so, it uses nearby color evidence or the residual foreground with a margin based on the square root of the typical amount. Using all flagged regions together in the initial experiment confused a surplus elsewhere with a fragment in an empty cell. Restricting the residual check to the affected compartment fixed that regression.

## Results

Scores are pooled Dice percentages for seeds 42 and 7. The final column gives mean structural Dice over all 81 damaged trays.

| Pushpin policy | Logical | Structural | Combined | Mean structural |
|---|---:|---:|---:|---:|
| Previous | 88.542 / 88.976 | 3.510 / 3.506 | 82.249 / 81.583 | 6.643 / 6.466 |
| Inventory only | 91.762 / 91.975 | 15.451 / 15.794 | 90.556 / 90.767 | 5.728 / 5.748 |
| Reconstructed dividers | 91.962 / 92.180 | 15.451 / 15.794 | 90.758 / 90.975 | 5.728 / 5.748 |
| Fine color outline | 91.962 / 92.180 | 47.644 / 47.793 | 91.437 / 91.652 | 31.390 / 31.411 |
| Wide color outline | 91.962 / 92.180 | 50.729 / 50.834 | 91.410 / 91.624 | 27.669 / 27.690 |
| Adaptive outline and fragment review | 91.962 / 92.180 | **51.702 / 51.787** | 91.432 / 91.647 | **33.122 / 33.141** |

All 91 logical cases had overlap, with no alarms on the 138 healthy photos in either run. Structural overlap rose from 16 / 17 to 35 of 81. The new review lost overlap on damaged images 005, 011 and 068 in both runs and gained it on 22 / 21 others. False positive pixels on damaged images fell to 7,671 / 8,011. Correctly localized pixels rose to 14,133 / 14,283 out of 32,867. The remaining 46 complete misses are the main limitation. The decision thresholds and outline comparisons were informed by benchmark errors.

## Reproduction

The last policy uses the adaptive outline. The evaluation reads only healthy photos for training and calibration. Test masks enter the scoring function separately.

```bash
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .artifacts/vision/bin/python -u -m normal_parts.site_inventory_route --surfaces ~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{splicing_connectors,pushpins}
```
