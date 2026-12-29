# What limits the transferred logical detector?

The [mixed swap model](SITE_DISTANT_SWAP.md) ranked some real defects highly but rarely crossed the maximum healthy validation score on bags, pins or connectors. We tested three possible causes. The rectangular grid might be too coarse, the cells might be in the wrong order, or the alarm level might be too strict.

## Measuring the limits

The [diagnostic](normal_parts/site_swap_calibration.py) counts the area of each of the 256 grid cells after nearest-neighbor resizing and how much of the annotation it overlaps. We compare three pooled Dice numbers separately for each product.

- **Validation** uses the actual threshold set from healthy validation photos.
- **Best threshold** uses the real annotations to try all distinct cutoffs on the same scores, including healthy test photos. It keeps equal scores together.
- **Best grid** uses the actual fraction of each cell covered by the annotation as its score. This gives the maximum pooled Dice available to any choice of whole cells. Adding a cell improves Dice exactly when its covered fraction exceeds half the current Dice. At the optimum, sorting by this fraction therefore includes every necessary cell before every unnecessary one.

The last two columns use defect labels and are upper bounds for diagnosis only. The detector never sees those values. The code also reports a separate mean of best individual cutoffs over defective photos.

| Product | Validation 42 / 7 | Best threshold 42 / 7 | Best grid |
|---|---:|---:|---:|
| Juice bottle | 19.98 / 22.69% | 55.45 / 55.39% | 87.89% |
| Breakfast box | 44.52 / 43.89% | 56.23 / 55.71% | 91.30% |
| Screw bag | 0.07 / 0.01% | 20.56 / 19.79% | 91.73% |
| Splicing connectors | 0.42 / 0.26% | 31.33 / 30.33% | 93.91% |
| Pushpins | 0.10 / 0.21% | 9.10 / 8.85% | 82.40% |

No product can reach 80% pooled logical Dice by changing only this threshold. For pushpins the grid can represent over 82% pooled Dice, yet even choosing a separate threshold per defective photo only gives about 27% mean Dice. The corresponding ideal grid mean is 64.73%. Both ranking and spatial detail need improvement.

## Two attempted corrections

Standardizing the score at each position using 72 healthy training photos and then recalibrating on healthy validation images reduced the best pooled threshold result for every product at both seeds. It particularly hurt the operating point on boxes, which fell to 6.52% and 9.66%.

We also [searched the healthy reference bank](normal_parts/site_swap_memory.py) at each location. We compared the fourth nearest standardized patch distance using either six summary measurements or 16 small color samples per cell. The latter preserves more local layout. The best pooled threshold for pushpins was 7.60% and 7.49% respectively. Dividing by the median distance plus 0.01 gave 10.91% and 7.35%. These controls do not solve the ranking problem.

## Spatial averaging

A narrow high response can raise the healthy maximum for an entire product. We averaged scores over square windows before calibrating a new healthy maximum for each method and product. Every method sees the same 575 healthy and 561 logically defective photos. Each pair shows seeds 42 and 7.

| Width in cells | Pooled logical Dice | Mean logical Dice | Logical photos touched | Healthy alarms |
|---|---:|---:|---:|---:|
| 1 | 14.74 / 14.97% | 9.23 / 9.90% | 142 / 145 | 13 / 11 |
| 3 | 21.01 / 20.61% | 12.77 / 12.76% | 132 / 136 | 9 / 9 |
| 5 | 25.69 / 25.73% | 13.07 / 13.04% | 134 / 123 | 12 / 3 |
| 7 | 27.29 / 27.04% | 12.50 / 12.33% | 148 / 142 | 21 / 13 |

Wider windows improve pooled Dice, with much of the gain on bottles and boxes. They can also raise false alarms, especially on pushpins. At width five, local distance alone reaches 19.68% pooled Dice and pair disagreement reaches 23.71%. The mixed network exceeds both at the same width.

## Selecting or combining widths

For each product we copied blocks of width 2, 4 and 6 on the grid using the last 72 healthy training images. For each size we tried both corresponding positions and independently drawn source positions. We selected the width maximizing mean grid Dice on these 432 examples. Each width uses a threshold set by the maximum on the separate healthy validation set. At both seeds, bottles, bags and pins selected width three. Boxes and connectors selected width one. The second rule asks at least two of the four fixed widths to flag the same cell. The selected width never gets an extra vote.

| Method | Pooled logical Dice | Mean logical Dice | Logical photos touched | Healthy alarms |
|---|---:|---:|---:|---:|
| Synthetic selection | 19.93 / 19.56% | 12.77 / 12.78% | 148 / 151 | 15 / 14 |
| Two widths agree | 26.04 / 26.01% | 13.47 / 13.49% | 133 / 128 | 8 / 3 |

Agreement increased both Dice measures and reduced healthy alarms compared with the original unsmoothed model, but completely missed more logical cases. Applying the same agreement rule to local distance alone gave 19.97% pooled Dice and pair disagreement gave 23.83%.

| Two widths agree | Pooled Dice 42 / 7 | Cases touched 42 / 7 |
|---|---:|---:|
| Juice bottle | 49.12 / 49.46% | 78 / 78 of 142 |
| Breakfast box | 54.90 / 54.59% | 40 / 38 of 83 |
| Screw bag | 0.05 / 0.02% | 1 / 1 of 137 |
| Splicing connectors | 1.15 / 1.19% | 3 / 3 of 108 |
| Pushpins | 0.51 / 0.30% | 11 / 8 of 91 |

This experiment measures the standalone transferred network. The stronger inventory detector remains unchanged. We examined benchmark outcomes while choosing these experiments and the agreement rule. Independent generalization remains unproven.

## Reproduction

Use the environment and ordered paths in the [swap experiment](SITE_DISTANT_SWAP.md#reproduction).

```bash
python -m normal_parts.site_swap_calibration --memory "${roots[@]}"
```

The optional memory check evaluates the four reference bank controls. The final summaries give pooled Dice, mean Dice, overlapping logical photos and healthy alarms. Each array lists widths 1, 3, 5 and 7 followed by selection and agreement. Method indices 0 through 3 indicate local distance, pair disagreement and mixed network seeds 42 and 7.
