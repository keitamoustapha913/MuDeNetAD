# Do the patches that trigger an alarm explain the damage?

The [regional transfer model](SHARED_TALLY.md) ranked damaged pushpin photos above healthy photos in more than 96% of comparisons. Its masks still overlapped damage in only 11 / 18 of 81 photos. A strong score on a whole image could reflect unrelated differences in the rest of the photograph.

## Test the alarm after a simulated repair

We first run the inspector without annotations. In a separate diagnostic, find every grid square touching annotated damage and replace its visual group probabilities with the mean from the three closest healthy examples. Recompute the neighbors and the image alarm. Repeat with an extra square of margin, then with that same expanded region shifted by 529 places around the flattened 1,024-cell grid.

This tests a change to the representation. It cannot restore an actual product. The shifted control can overlap the original region. The audit reports totals before and after each intervention, so equal totals alone do not prove that the same individual images triggered alarms. Ground truth only enters scoring and this diagnostic.

## Learn a finer outline

The regional grid can cover multiple parts in one square. We added a network that works at the evaluation resolution, with the longer edge at 640 pixels.

1. Quantize each color channel to 64 levels. For each possible color, measure distance to the nearest color seen at least once, ten times or a hundred times in healthy reference images.
2. On each source product, build the color reference from 48 healthy photos. Take four crops from each of the other 48 and blend a random color into an elliptical area, leaving some crops clean. Train a convolutional network on all four source products. It receives the three log-transformed color distances and local differences from two neighborhood averages.
3. For the fifth product use 96 healthy reference photos and no weight updates. Smooth the distance to the closest observed color over a three by three window. A warning needs a value above the maximum over healthy validation images. Keep connected regions of positive network predictions that contain one of these unusual pixels.

The direct comparison uses the same warning but marks all smoothed distances above 70% of the healthy limit. Both the direct and learned additions keep the earlier mask and add newly marked pixels. We also evaluate the learned color detector alone.

The color quantization, simulation design and warning rules remain engineered. The five products rotate through the held-out position. Benchmark failures influenced development, so independent evaluation remains necessary.

## Alarm counts after the simulated repair

Pairs show seeds 42 and 7. These counts measure the earlier image alarm before either color check.

| Product | Original | Replace damage cells | Also replace neighbors | Shift expanded region |
|---|---:|---:|---:|---:|
| Juice bottle | 15 / 16 | 3 / 5 | 2 / 3 | 15 / 16 |
| Breakfast box | 15 / 18 | 2 / 5 | 1 / 3 | 10 / 10 |
| Screw bag | 13 / 10 | 7 / 6 | 6 / 4 | 8 / 8 |
| Pushpins | 73 / 49 | 73 / 42 | 71 / 41 | 72 / 44 |
| Splicing connectors | 8 / 13 | 3 / 3 | 2 / 1 | 6 / 12 |

On bottles, changing the damaged region removed far more alarms than changing a different region. On pushpins the expanded repair and shifted control were within three alarms of each other. The high image AUROC on pushpins gives little assurance that the score responds to the actual damage. This diagnostic cannot identify the cause of the remaining signal.

## Transfer results

Dice columns average the five product percentages equally. Counts add up across all test images.

| Method | Logical Dice | Structural Dice | Combined Dice | Logical hits / 561 | Damage hits / 432 | Healthy alarms / 575 |
|---|---:|---:|---:|---:|---:|---:|
| Regional model | 27.95 / 21.84 | 9.18 / 9.64 | 25.49 / 20.43 | 156 / 165 | 50 / 61 | 17 / 15 |
| Regional plus direct color | 27.97 / 21.86 | 11.50 / 11.09 | 25.77 / 20.67 | 165 / 174 | 125 / 128 | 32 / 31 |
| Color network alone | 0.43 / 0.38 | 20.77 / 20.33 | 2.43 / 2.32 | 18 / 17 | 92 / 91 | 12 / 13 |
| Regional plus color network | 28.13 / 22.02 | 17.34 / 15.66 | 26.56 / 21.35 | 165 / 173 | 124 / 126 | 28 / 28 |

| Product | Earlier structural Dice | Color network alone | Combined model structural Dice | Combined damage hits |
|---|---:|---:|---:|---:|
| Juice bottle | 19.75 / 25.88 | 50.16 / 49.21 | 52.32 / 50.09 | 31 / 32 of 94 |
| Breakfast box | 4.34 / 3.87 | 2.01 / 1.71 | 6.23 / 5.47 | 16 / 13 of 90 |
| Screw bag | 8.90 / 8.61 | 12.17 / 11.14 | 9.67 / 10.33 | 24 / 23 of 82 |
| Pushpins | 2.60 / 1.93 | 33.27 / 33.69 | 5.76 / 3.65 | 36 / 35 of 81 |
| Splicing connectors | 10.32 / 7.90 | 6.24 / 5.87 | 12.71 / 8.76 | 17 / 23 of 85 |

Adding the network improved structural Dice over the regional model in all ten comparisons. The direct color rule found slightly more damaged photos but raised more healthy alarms. Most of the average Dice advantage of the learned outlines came from bottles. On pushpins even the direct addition beat the learned addition. The learned color detector alone found 30 / 29 damaged pushpin photos. Keeping the earlier masks found more cases but greatly reduced Dice.

An important next test is whether normal examples and simulated edits can teach the network when to trust each outline. Colors alone cannot readily expose a missing part or a bend in an otherwise ordinary metal tip. The separate hybrid inspector and its benchmark scores are unchanged.

## Reproduction

Run in the repository root with the five product paths in the order shown. Use write in place of verify to regenerate the two archives.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for seed in 42 7; do
  python -B -m normal_parts.shared_pigment_report verify "$seed" /data/juice_bottle /data/breakfast_box /data/screw_bag /data/pushpins /data/splicing_connectors
done
python -B -m unittest tests.test_shared_pigment
```

Audit rows contain the seed, held-out product, audit tag and structural alarm counts for original, repaired, expanded and shifted regions. Other rows contain the seed, product, method, logical Dice, logical hits, structural Dice, structural hits, combined Dice and healthy alarms. Verification compares all fields at the displayed precision. Dice includes healthy false positives. A hit means at least one defective pixel was highlighted.
