# How much of a color belongs in a normal photograph?

A small patch of discoloration can resemble a reflection. In two screw-bag runs the existing inspector highlighted about 1,900 pixels on damaged bag 020 and missed every one of its 642 marked pixels. On bag 031 it covered the entire patch but highlighted about four times too much area.

We counted similar colors in each normal training photograph, grouping by brightness and channel differences. For each neighborhood of colors we saved the largest count observed in a single training image. In a new photograph we compared the square root of the count with that reference. A large absolute increase sometimes came from normal changes in a widespread background color. Dividing the increase by one plus the square root of the reference count gave more weight to colors that were previously rare.

We mapped the scores back to pixels and averaged over windows of 3, 7 and 15 pixels. Each scale needs a peak above the maximum on good validation photos. A warning grows through connected pixels above a quarter of that maximum. The scales must all fire, though they can highlight different pixels. With no prior warning we use the middle scale. To replace a warning all three areas must be smaller and the middle area must be less than half the previous one. We then use the widest window. These are manually chosen rules. The inspector uses them only on the mobile inventory route.

## Retrospective replay

| Pooled structural Dice | Start 42 | Start 7 |
|---|---:|---:|
| Previous inspector | 68.99% | 71.53% |
| Replace whenever the middle scale fires, absolute increase | 52.68% | 56.33% |
| Replace whenever the middle scale fires, relative increase | 68.87% | 71.04% |
| Relative increase, fill empty predictions only with three scales | 69.16% | 71.84% |
| Relative increase, fill and narrow | 70.47% | 73.61% |

Mean Dice per damaged photo rose from 55.01% to 57.37% and from 58.51% to 62.51%. Complete misses fell from 21 to 19 and from 18 to 14 out of 82 damaged bags. No logical or good photograph changed. Bag 020 now had 597 correctly highlighted pixels out of 793 predicted. Bag 031 lost 179 correct pixels but dropped to 804 predicted pixels, with 750 correct.

Only three and five images changed across the two runs. Resampling good and damaged photographs separately 5,000 times gave 95% intervals of 0 to +3.65 and +0.31 to +4.50 percentage points for the pooled gains. The same test photographs guided development. Both runs remain below 85%.

## Reproduction

Use the screw-bag dataset as ROOT. The first two outputs are the candidate archives. The full command needs an existing output directory. Repeat the last command for start 7.

```sh
python -m normal_parts.color_abundance ROOT normal_parts_abundance.json.xz
python -m normal_parts.color_abundance ROOT normal_parts_relative_abundance.json.xz --relative
python -m normal_parts.abundance_results
python -m normal_parts.repeated_inspector_check 42 ROOT OUTPUT --abundance
```

## Can a neural network draw the stain boundary?

We added two input channels to a small segmentation network. One encodes how rare the color is in normal images and the other measures its relative increase in the current photo. During training we compared each image to the opposite half of the training set and generated translucent elliptical stains with varied opacity, color and softness. We updated the image histogram using the altered crop, an approximation at the blurred crop edges. Inference uses the full photo and all normal training images.

| Pooled structural Dice | Start 42 | Start 7 |
|---|---:|---:|
| Relative increase with size check | 70.47% | 73.61% |
| Replace with neural prediction at local peaks | 62.49% | 70.59% |
| Replace with high-confidence neural region | 66.41% | 71.03% |
| Median area of prior, high-confidence prediction and widest color scale | 70.59% | 74.06% |

For the last row we required both additional predictions to exist and kept the entire mask of median size. We screened different scales on the same benchmark. The median changed three and eleven photos, without recovering any more missed defects. The 95% resampling intervals for the gains were −0.60 to +1.04 and −0.17 to +1.31 points. We left this experiment out of the integrated detector.

Run `python -m normal_parts.stain_support SEED ROOT OUTPUT` with starts 42 and 7. The grouped archive is `normal_parts_stain_support.json.xz`. Run `python -m normal_parts.stain_results` for the replay and other scales.

## Integrated verification

The two complete mobile fits reproduced the expected route and per-photo counts on all 682 evaluations. This verifies area and overlap counts, without establishing pixel identity. Logical Dice remained 96.58% and 96.30%. Combined Dice reached 96.09% and 95.85%. Five and six good bags still triggered alarms. Run `python -m normal_parts.abundance_progress` to check the grouped archive `normal_parts_abundance_live.json.xz` against the replay and rebuild the five-product comparison.
