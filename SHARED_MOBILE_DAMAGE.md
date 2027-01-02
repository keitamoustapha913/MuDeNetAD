# Can a damaged part still be recognized as present?

This experiment extends the [standalone inventory detector](SHARED_MOBILE_ALIGNMENT.md). The [main five-product inspector](FIVE_PRODUCT_PROGRESS.md) is unchanged.

A missing object can leave almost any part of a bag empty. A broken object can leave most of its outline visible. Confusing the two leads to very large warnings. In seed 42, seven damaged bags each triggered a warning covering over 133,000 pixels. Across all 82 damaged bags the reference masks contain 148,078 pixels in total. This motivated a test of whether a network could recognize local damage before accepting a broad inventory warning.

## How the network learns

The earlier search discovers how many compact objects recur and how large their patches are. For each of 360 healthy bags we use the strongest matches as examples of parts and weaker matches as examples of background. These guesses can be wrong.

We partially erase a patch at a random angle and mark the pixels whose brightness changed by more than 20% of the intensity range. A network learns to predict both the presence of damage and its outline. At inspection time we turn each patch four ways, rotate predictions back and average them before deciding which pixels to mark.

We compare the predicted area on each of the expected parts with the largest such area seen on the 360 training and 60 validation photos. A larger area triggers a local warning. We also try using only the 60 validation photos to set the limit, and using the network's damage score instead of area. Neither test labels nor defect masks enter training or calibration. We used benchmark errors to design and compare these choices, so a blind test is still needed.

## Results

Each pair shows seeds 42 and 7. A hit means at least one correct pixel on a damaged photo.

| Decision | Structural Dice | Hits of 82 | Healthy alarms of 122 | Logical Dice |
|---|---:|---:|---:|---:|
| Previous warnings | 0.967 / 0.818% | 9 / 11 | 1 / 5 | 92.482 / 89.531% |
| Replace using damage score | 1.202 / 1.049% | 12 / 15 | 1 / 5 | 92.482 / 89.531% |
| Replace using area with validation alone | 1.559 / 1.561% | 15 / 18 | 4 / 8 | 90.502 / 87.521% |
| Fill empty predictions using area with all healthy examples | 1.309 / 1.113% | 14 / 16 | 1 / 5 | 92.482 / 89.531% |
| **Replace using area with all healthy examples** | **1.309 / 1.346%** | **14 / 16** | **1 / 5** | **92.482 / 89.531%** |

The last option found five additional damaged bags in each run. Replacing an existing warning improved two more outlines in seed 7 and none in seed 42. The seven original oversized warnings in seed 42 remain unresolved. The local check depends on the damaged part still ranking among the strongest matches. A useful next test would measure whether the missing parts appear among weaker matches before changing the network again.

The validation-only limit added three healthy alarms and lost one logical hit per run. We favor the stricter area check. Combined Dice rose from 85.488 / 81.341% to 85.495 / 82.812%. Large logical masks dominate that score. Structural Dice remains far below 85%. Only screw bags activated this search across the five products.

## Reproduce

From the repository root with the five datasets unpacked, run

```bash
.artifacts/vision/bin/python -B -m normal_parts.shared_mobile_damage_report \
  .artifacts/cross/{screw_bag,breakfast_box} ~/Downloads/juice_bottle \
  .artifacts/five/{pushpins,splicing_connectors} | diff -u shared_mobile_damage.txt -
```

The [report](shared_mobile_damage.txt) lists logical Dice, logical hits, structural Dice, physical hits, combined Dice, healthy alarms and mean logical Dice. Scores are percentages. A repeat fit on cached grayscale photos counted annotation pixels on the prediction grid and reproduced all ten test rows.
