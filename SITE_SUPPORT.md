# How much of an end piece is damaged?

After the [material profile experiment](SITE_GRADIENT.md), connectors had the lowest pooled structural Dice. Sometimes one small tab was damaged. Other photos showed a whole end piece with an unfamiliar appearance. On structural photo 077 the first run highlighted 21,212 pixels without touching the 2,307 marked pixels. On 065 it covered most of the marked area but included over 27,000 extra pixels.

## Learn color coverage from good end pieces

The [support discovery check](SITE_PAIR.md) selected only connectors among the five products. A damaged part can lose most of its strong color. To keep it visible, threshold brightness and use morphological closing and opening to separate the two broad objects from the thin span and background. Fit a rotated rectangle to each object. Both rectangles were found on all 360 normal training photos.

Align both views, reflect the second and measure the proportion of strongly colored pixels along each of 64 rows. Learn the normal size range and which columns usually contain color. For each normal profile make three examples. Keep one intact, reduce color coverage over a random interval in another, and reduce it across the whole profile in the third. Train a one-dimensional convolutional network to identify the affected rows. It receives no tab counts or manually supplied locations.

The strongest seven-row average must exceed the maximum on usable normal validation images. Use the more suspicious end. If over half the rows score above 0.5, outline the whole rectangle. Otherwise mark the predicted rows within the learned column range. Project the outline back to the original photograph.

A first trial overwrote warnings on extra wires. We now count strongly colored pixels in each column of the central quarter of the scene along the learned axis. Preserve the earlier prediction if the 90th percentile exceeds the maximum such value on good validation photos. This rule assumes that extra paths increase thickness. Alignment, synthetic training changes and thresholds are engineered. Test failures influenced the design.

## Connector results

Each pair lists seeds 42 and 7 on the same images.

| Outline policy | Logical Dice (%) | Structural Dice (%) | Mean per damaged photo (%) | Complete physical misses out of 85 |
|---|---:|---:|---:|---:|
| Previous | 86.89 / 86.61 | 45.58 / 46.49 | 30.51 / 29.15 | 39 / 38 |
| Always whole end | 86.61 / 86.33 | 52.79 / 51.98 | 39.31 / 37.18 | 24 / 24 |
| Always predicted rows | 86.82 / 86.52 | 55.36 / 54.24 | 43.08 / 41.36 | 24 / 24 |
| Choose by affected fraction | 86.82 / 86.52 | 66.13 / 64.76 | 45.85 / 44.10 | 24 / 24 |
| Also preserve thick spans | 86.89 / 86.61 | 66.13 / 64.76 | 45.85 / 44.10 | 24 / 24 |

The final policy changed 29 damaged connector predictions per run. It left logical and good predictions unchanged. In the first run, photo 077 now has 2,161 correct pixels in a 2,908-pixel prediction. On photo 065 the mask covers 17,745 of 17,804 affected pixels with 18,698 predicted.

Across all five products, pooled structural Dice rose from 71.40% / 70.52% to 74.10% / 72.88%, and mean per damaged photo from 38.42% / 38.88% to 41.44% / 41.83%. There were 163 / 160 complete physical misses and 24 / 28 good alarms. Logical Dice stayed at 85.99% / 85.76% and combined Dice reached 85.07% / 84.87%. All five pooled structural targets remain open. The method inspects only one end and cannot establish generalization beyond this development benchmark.

## Reproduction

Pass the five collection paths in the shell array named roots. The second command replays the committed counts independently of training.

```bash
python -m normal_parts.site_support_check "${roots[@]}"
python -m normal_parts.site_support_results
python -m unittest tests.test_site_support
```

Fresh fits at both seeds matched the archived decisions on all 312 connector photos, including intersection and area counts for changed masks. This used placeholder masks for incoming predictions. Earlier stages were replayed from their counts.
