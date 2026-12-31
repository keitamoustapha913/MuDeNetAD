# Can the network learn how much material should be present?

Imagine covering part of a photograph and asking how much of each color should be under the cover. The experiment divides a photograph into 64 zones. A network groups small patches by appearance. A second network predicts the fraction of each group in hidden zones from the visible ones. Each zone gets a turn under the cover. We also try predicting the same training average every time. Healthy validation photos set the alarm thresholds.

## A controlled example

Two distant squares share four red dots. Each square holds one, two or three. We swap the second square between images so each square looks familiar by itself but the total changes. The first encoder missed the altered square in all 90 cases at both seeds. We then trained an encoder to recover clean features after adding noise, changed the scale floor and replaced the balancing objective with a small penalty for uncertain assignments. These changes were tested together.

| Single-zone masking | Seed 42 | Seed 7 |
|---|---:|---:|
| Mismatches flagged anywhere | 90/90 | 90/90 |
| Changed square flagged | 78/90 | 88/90 |
| Healthy images flagged | 1/90 | 0/90 |
| Mismatches flagged after breaking the relationship in training | 0/90 | 1/90 |

Both squares can look wrong relative to each other. The experiment supports learning a relationship. Each dot occupies exactly one cell, so counting dots and measuring red area give the same answer. Averaging within zones also discards the arrangement of cells.

## What happened on real products?

These are standalone pooled logical Dice percentages with the new encoder, shown as seed 42 / seed 7. The same method was fitted separately to each collection.

| Product | Training average | Predicted from visible zones |
|---|---:|---:|
| Juice bottle | 0.12 / 0.26 | 39.20 / 47.08 |
| Breakfast box | 29.63 / 31.51 | 46.40 / 39.32 |
| Screw bag | 0.12 / 0.00 | 0.00 / 0.00 |
| Pushpins | 0.42 / 1.40 | 16.61 / 2.76 |
| Splicing connectors | 8.14 / 8.27 | 20.62 / 15.57 |

Predicting from context reduced average healthy validation error on all five products at both seeds. The detector still paints whole zones and failed on freely moving hardware. The [integrated inspector](PAIRED_LIVE.md#full-five-product-comparison-at-seed-7) remains unchanged. This experiment used the same development benchmark.

## Reproduction

Use the five product directories as positional arguments in the vision environment. Reports store normal validation errors with aligned and cyclically shifted predictions, plus counts for every nonempty test prediction.

```bash
python -B -m occupancy_control
python -B -m occupancy_control --stable
python -B -m occupancy_check "${roots[@]}"
python -B -m occupancy_check --stable "${roots[@]}"
python -B -m occupancy_audit five_fresh_42.txt occupancy_results.txt occupancy_stable_results.txt
python -B -m unittest tests.test_occupancy_completion tests.test_moving_groups
```
