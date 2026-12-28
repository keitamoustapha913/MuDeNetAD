# Can one network find parts on moving and fixed products?

The [shared spatial decoder](SITE_SPECTRAL_MASK.md) rarely overlapped logical defects in bags and trays. We tested whether explicit centers and set comparisons help explain this failure. This is a standalone diagnostic. The five-product detector and its reported scores are unchanged.

## Learning from healthy photographs

The [gradient search](PEAK_SET.md) on every twelfth training image found a clear gap between expected and extra peaks on two of five collections. The separation ratios were 0.934 for bottles, 0.921 for boxes, 1.236 for bags, 1.792 for trays and 0.939 for connectors. Only ratios above one qualified. The search supplied four centers per bag and fifteen per tray, including on uncertain training examples.

We rescale grayscale photographs to a common six-pixel part radius and draw one-pixel-radius targets at those centers. A shared convolutional network trains on rotated windows from alternating collections. A second shared network learns eight numbers per part from the [healthy set objective](SITE_CORRESPOND.md). Its control shuffles parts between photos during training. Both encoders receive the same training crops. Validation uses centers predicted by the first network.

At inference the learned path uses the center network alone to propose locations. The evaluation separately runs gradient voting as a control. Both methods suppress nearby maxima and use a cutoff halfway between the fifth percentile of the weakest expected score and the 95th percentile of the strongest extra score on healthy validation images. These percentiles can cross. A cutoff does not guarantee separation.

We retain the same healthy spatial model for both paths. At fixed sites we mark unmatched positions and extra detections after minimum-distance assignment. On mobile populations a shortage marks the learned support area and a surplus marks all candidates. For a complete mobile set we also test one-to-one matching against healthy references. An excessive matching cost marks the whole support. This broad prediction cannot identify which individual part is wrong.

## What changed?

Each pair shows seeds 42 / 7. Healthy center agreement counts the strongest expected number of peaks within one full-resolution radius of their assigned gradient centers, before thresholding. Agreement reached 99.80 / 98.57% on bags and 100 / 100% on trays. The original search can itself make mistakes.

### Bags

There are 122 healthy, 82 structurally defective and 137 logically defective photos. Hits require at least one annotated pixel. Mean logical Dice gives each logical photo equal weight. Pooled logical Dice includes healthy false positives. Structural alarms measure how often this inventory check fires on damaged products.

| Method | Healthy alarms | Structural alarms | Logical hits | Mean logical Dice | Pooled logical Dice |
|---|---:|---:|---:|---:|---:|
| Gradient count | 2 | 17 | 28 | 12.53% | 33.17% |
| Neural count | 9 / 11 | 19 / 25 | 27 / 26 | 11.24 / 10.70% | 29.14 / 26.79% |
| Neural count and shuffled encoder | 11 / 11 | 20 / 25 | 30 / 26 | 13.02 / 10.70% | 34.03 / 26.79% |
| Neural count and intact sets | 11 / 11 | 21 / 25 | 52 / 37 | 24.57 / 17.28% | 60.49 / 45.13% |
| Intact sets with complete validation sets for matching | 15 / 13 | 23 / 28 | 54 / 54 | 25.77 / 25.20% | 60.41 / 58.43% |

The matching limit is the maximum cost on healthy validation images. If a part went undetected, filling the set with a weaker candidate could inflate that maximum. Restricting this calibration to photos with the expected number of above-threshold peaks increased sensitivity to randomly mixed validation sets from 58.3 / 11.7% to 69.1 / 50.0%. The count cutoff still uses every healthy validation image. The extra false alarms cost pooled Dice in the first run.

### Trays

The gradient count overlapped one of 91 logical defects. Neural counts overlapped 7 / 6, with 3 / 3 alarms on 138 healthy trays. Mean logical Dice was 1.37 / 0.38%, with pooled Dice of 0.90 / 0.45%. The fixed-site path skips mobile inventory matching. A center can remain visible when the contents of that site change. The next comparison needs to measure the appearance around each site while keeping the detected geometry fixed.

## Reproduction

Run in the order bottle, box, bag, tray, connector. The order controls training alternation.

```bash
python -m normal_parts.site_center_field_check "$JUICE" "$BREAKFAST" "$BAGS" "$PINS" "$CONNECTORS"
python -m unittest tests.test_site_center_field tests.test_site_correspond tests.test_site_correspond_flags
```

All fits and calibration use healthy images. Test results informed the investigation. The experiment retains engineered scale discovery, peak selection, assignment and outline rules. It does not show blind generalization.

A fresh run of the final comparison reproduced the tables above for both seeds, including the first-layer weight digests from the interactive experiment. An earlier separate process before the complete-set control was added gave 12 healthy bag alarms and 26.80% pooled Dice for seed 42 with neural counts, and 59.34% pooled Dice with intact sets. That process also flagged two structurally damaged trays at seed 7 versus three here. The exact source of the variation is unresolved. The gradient control was unchanged. These observations support the direction of the matching gain without establishing bitwise reproducibility.
