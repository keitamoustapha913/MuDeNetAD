# When does a small patch explain a large warning?

The [material exchange check](SITE_EXCHANGE.md) corrected four mixed boxes, but 57 / 53 of the 90 physically damaged boxes still had no overlap. In box 029 the previous warning covered 76,372 pixels and missed every one of the 4,310 marked pixels. A stain can change the statistics of a whole region while occupying only a small part of it.

## Comparing like with like

Use the previous selection from normal photographs. Only the breakfast boxes followed the spatial route with a single appearance group. Two networks trained to predict patch location identify recurring regions by agreement. Within each region, standardize the twelve color and texture features and scale their principal directions by the inverse square root of the variance plus 0.02. This makes changes in usually consistent properties stand out.

Each seed samples up to 2,048 normal training patches per region. At every grid point we measure distance to the nearest sampled patch in that region. Subtract the median distance at that position on normal validation images, divide by the gap to its 95th percentile with a floor of 0.5 and discard negative values. Smooth the map, then normalize by the strongest response on any validation photo. The patch comparison is statistical and uses the regions learned by the neural networks.

An empty mask can receive a new outline when the normalized peak exceeds 1.1. For an existing warning the peak must exceed one. The final policy also requires all of the following.

- The original outline occupies more than one eighth of the photo.
- Pixels above 20% of the peak cover less than a third of the original predicted area.
- The [learned balance](SITE_BALANCE.md) deviation of a reliable region does not exceed the local peak.
- No directed transfer of material between distinct regions exceeds three validation ranges in both classifiers.

Draw the new outline above 40% of the peak. These checks compare areas and scores. They do not require the new region to lie within the old outline. Thresholds, alternative outline sizes and selection rules were explored with benchmark feedback. The training references and calibration photographs were normal.

## Results on breakfast boxes

Paired values use starts 42 and 7. The underlying region, balance and transfer checks share both network starts.

| Policy | Logical Dice (%) | Structural Dice (%) | Mean per damaged photo (%) | Complete physical misses | Good alarms |
|---|---:|---:|---:|---:|---:|
| Previous | 84.74 / 84.67 | 71.66 / 71.52 | 23.17 / 27.89 | 57 / 53 | 4 / 5 |
| Add to empty masks only | 84.74 / 84.65 | 72.02 / 71.74 | 31.54 / 35.51 | 45 / 41 | 5 / 7 |
| Replace on peak alone | 70.67 / 71.00 | 38.21 / 36.67 | 26.94 / 29.83 | 44 / 40 | 5 / 7 |
| Also require limited spread | 79.52 / 80.22 | 68.26 / 67.22 | 31.16 / 35.45 | 44 / 40 | 5 / 7 |
| All checks | 85.44 / 84.65 | 80.73 / 78.58 | 34.49 / 38.39 | 44 / 40 | 5 / 7 |

In the first run, box 029 now has 3,517 correctly marked pixels in a 3,881-pixel prediction. Box 014 shows the tradeoff. Its false positive area fell sharply, but coverage fell from 4,178 true pixels to 1,879. A smaller warning on good photo 007 also contributed to the first run's pooled score. It remains a false alarm.

Across five products, pooled structural Dice rose from 64.78% / 65.03% to 69.78% / 68.97%, with 178 / 174 physical misses and 24 / 28 false alarms. Logical Dice reached 85.99% / 85.76% and combined Dice reached 84.64% / 84.47%. All five physical targets remain open. Other products kept their previous masks.

## Reproduction

The first command takes the five dataset paths in a shell array named roots. The second can run independently from the archived region scores and overlap counts.

```bash
python -m normal_parts.site_outlier_check "${roots[@]}"
python -m normal_parts.site_outlier_results
python -m unittest tests.test_site_outlier tests.test_site_balance
```

Fresh live fits at both seeds matched all 275 decisions per run and the intersection and area counts of all 19 / 20 changed masks. This check supplied placeholders of the previous predicted areas since the decision reads only those areas. It did not retrain all earlier stages.
