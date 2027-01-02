# Is the unusual color a stain or a separate object?

The [earlier palette check](SHARED_SITE_MATERIAL.md) often marked only a few unusual pixels on a foreign object. On other trays a small patch really was the entire defect. Growing every patch risked turning a small stain into an alarm covering a healthy part. We tested whether examples made from healthy components could distinguish those cases.

## A learned decision about the boundary

Only pushpins passed the same repeated-component check on the five products. We used the first 96 healthy training photos and kept the previous palette alarm, calibrated on 69 healthy validation photos. No new alarm is introduced. We change which pixels to mark after that alarm.

1. Find the colored components in each healthy photo. Their median area at evaluation resolution is 636 pixels. Use a surrounding band one fifth of the square root of that area, rounded to five pixels.
2. Take each whole component as an example of a separate object. Take its left half and its upper half as examples of partial patches. Measure the fraction of the band around each example covered by the original colored foreground.
3. Learn the cutoff that minimizes the sum of the two error rates, giving whole and partial examples equal weight. The [learned rule](normal_parts/shared_site_growth.py) classified a patch as separate when no more than 4.13% of its band was colored.
4. For a partial patch, retain both the palette and earlier detector masks. For a separate object, use the new material outline alone. This can remove a warning on the neighboring healthy pin.

A photo with several unusual regions gets one pooled border measurement. This assumes one interpretation applies across that photo. The foreground measurement, synthetic examples and expansion rules remain engineered.

## Following an object beyond the first unusual pixels

Use the median of 32 healthy reference photos as the background. At each pixel measure how much the strongest color channel changes from this reference across all 96 training photos. Require a change above four times the median absolute difference plus a noise allowance of one inside the multiplier. Exclude strongly colored material outside a one-pixel margin of the palette mask to avoid following nearby ordinary parts. Keep connected regions touching the palette mask and always retain the original unusual pixels. Reject growth when the connected area exceeds three median component areas.

The bridge comparison closes gaps with an elliptical kernel whose radius is one tenth of the square root of the median area, rounded to three pixels. Direct growth leaves gaps open. The sparse variant bridges only when the original unusual area is less than half the median component area.

## Results on real trays

Pairs are seeds 42 and 7. Mean structural Dice gives each damaged tray equal weight. Structural Dice pools pixels and includes false alarms on healthy trays. A hit requires one overlapping pixel.

| Decision and outline | Structural Dice | Mean structural Dice | Structural hits of 81 | Combined Dice |
|---|---:|---:|---:|---:|
| Previous palette addition | 51.227 / 50.020% | 44.875 / 46.945% | 59 / 63 | 84.698 / 84.506% |
| Grow and add every patch | 52.740 / 51.627% | 39.730 / 42.536% | 59 / 63 | 84.653 / 84.461% |
| Learned border, no growth | 55.614 / 52.949% | 46.391 / 48.187% | 59 / 63 | 84.793 / 84.576% |
| Learned border, bridge gaps | 61.032 / 58.216% | 47.977 / 49.773% | 59 / 63 | 84.829 / 84.613% |
| Learned border, bridge sparse patches | 63.381 / 60.333% | 49.002 / 50.798% | 59 / 63 | 84.869 / 84.653% |
| Learned border, direct growth | **63.538 / 60.467%** | **49.070 / 50.866%** | **59 / 63** | **84.873 / 84.657%** |

Direct growth preserved logical Dice at 85.176 / 85.017%, all 78 previous logical hits of 91 and two healthy alarms of 138 per run. It recovered 3,950 additional defective pixels per run and removed a net 4,186 / 2,870 incorrect pixels on damaged trays. It changed outline accuracy without gaining or losing a structural hit.

On photo 050, direct growth increased correct coverage from 169 to 1,306 of 1,380 pixels in seed 42. On photo 045, bridging marked 1,040 healthy pixels while direct growth marked only 16. Direct growth can still overreach. On photo 062 it raised coverage from 654 to 794 of 928 pixels but also increased incorrect pixels from 16 to 280.

The border comparison was motivated by reviewing test failures and the gap controls were added after seeing overgrowth. The measurements are retrospective. This model still misses 22 / 18 damaged trays and remains below 85% structural Dice. The shared inspector is unchanged.

## Reproduction

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m normal_parts.shared_site_growth_report \
  /data/juice_bottle /data/breakfast_box /data/screw_bag /data/pushpins /data/splicing_connectors
```

The [report](shared_site_growth_results.txt) uses the [material study's columns](SHARED_SITE_MATERIAL.md#reproduction), with two extra counts for correct and incorrect predicted pixels on damaged trays alone. Gains and losses compare each method with palette addition. The border header gives median area, band radius and cutoff. The select controls retain the earlier mask when it is very large or already covers half a small patch. Border add keeps the earlier mask even when a separate object is detected.

The original nine comparisons matched between full retraining and a replay using independently generated baseline masks. The two additional gap controls were evaluated twice using saved baseline masks, with identical reports. Both earlier palette controls matched their archived scores.
