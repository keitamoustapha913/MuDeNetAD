# Detecting faint discoloration

The [edge study](SHARED_BORDER.md) left 21 damaged screw bags with no correctly marked pixels. Several contained subtle changes in color. A locally consistent tint can disappear into the variation of individual shiny pixels. An isolated reflection can also produce a stronger color change than an actual stain.

## Learning a reference from healthy photos

The inspector averages colors over seven by seven pixels and represents each neighborhood with three measurements. These are mean brightness, green relative to red and blue, and the difference between blue and red. It groups brightness into 64 bins and each color difference into 128 bins. A bin seen at least three times belongs to the reference palette.

Each pixel receives its distance to the nearest supported bin. Nearby uncommon pixels form a candidate. The raw score adds their distances. A reflection near the edge of a healthy bag produced a large score, so we require the group's median distance inside the learned enclosure to exceed one learned part width. This can suppress genuine defects near the perimeter.

## Teaching the classifier

The first 48 healthy photos provide a provisional palette. The other 48 supply examples of uncommon colors on undamaged parts. For each of these photos we also simulate four elliptical tints with random color shifts. A candidate with at least 50 pixels is a positive example if more than 65% of its pixels fall within the simulated tint. Intact candidates with at least 50 pixels are negatives.

A small neural network scores ten features describing color distance, spatial spread, density, brightness and variation. Its predicted probability weights the raw distance sum. The final palette uses all 96 training photos. Each score has a separate threshold set to its maximum on healthy training and validation photos.

The combined method prefers the network's strongest candidate when it clears its threshold. Otherwise it uses the raw candidate if that score clears its own threshold. Small gaps are closed. For weak changes with no previous warning the outline expands two pixels. Existing warnings are extended only when the masks overlap by at least a quarter of the smaller area.

## Results

Pairs show seeds 42 and 7. A single correct pixel qualifies as a hit. Both controls use the same outline rules.

| Method | Structural Dice | Mean per damaged photo | Damage hits out of 82 | Healthy alarms out of 122 |
|---|---:|---:|---:|---:|
| Previous | 78.513 / 78.249% | 57.851 / 56.994% | 61 / 61 | 1 / 1 |
| Raw distance sum | 81.806 / 81.885% | 65.466 / 64.970% | 67 / 67 | 1 / 1 |
| Neural weighting | 82.030 / 82.109% | 65.691 / 65.173% | 67 / 67 | 1 / 1 |
| Neural with fallback | 82.244 / 82.320% | 66.427 / 65.909% | 68 / 68 | 1 / 1 |

Logical Dice stayed at 92.195 / 91.337%. Combined Dice rose to 92.008 / 91.165%.

The statistical score recovered photo 026, which the neural score alone missed. The neural score recovered photo 045, which the statistical score alone missed. Combining the checks also recovered photos 020, 031, 042, 049 and 051. Both runs still missed every damaged pixel in 14 of 82 photos.

In each run 20 individual damage outlines improved and three worsened. In the first run the largest declines were 10.1 Dice points on photo 058 and 8.9 on photo 046. In both cases the expanded warning included too much surrounding material. Photo 078 lost about 0.1 point. These comparisons use the existing benchmark, whose errors informed development.

The palette, synthetic color distribution, spatial filters and fusion rules are engineered. The classifier learns to rank local changes. This study does not demonstrate blind transfer to new products.

## Reproduction

The [report](normal_parts/shared_shade_report.py) checks for recurring moving parts on healthy samples from all five collections. Only screw bags qualify. It refits the previous inspector, checks its pooled metrics and counts against the [previous archive](SHARED_BORDER.md) and evaluates all 341 bag photos. Other products retain their archived scores. Column four of active rows counts training examples for the classifier.

```sh
for seed in 42 7; do
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B -m normal_parts.shared_shade_report verify "$seed" \
    ~/Downloads/juice_bottle .artifacts/cross/breakfast_box .artifacts/cross/screw_bag \
    .artifacts/five/pushpins .artifacts/five/splicing_connectors
done
```

[Seed 42 report](shared_shade_42.txt) · [Seed 7 report](shared_shade_7.txt)
