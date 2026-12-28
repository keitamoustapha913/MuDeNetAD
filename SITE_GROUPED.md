# Can the network learn to look beyond a damaged region?

The [earlier attention network](SITE_ATTENTION.md) predicted hidden patches well on healthy photos. Much of its evidence came from nearby cells. A single displaced component can affect several of those cells at once.

## What changes in training

We compare a healthy query with two healthy references and record which photo is closer at each cell and by how much. We then replace a rectangular group of these observations with those from a different healthy query compared against the same two references. We keep the original preference at one hidden cell as the training target. The network sees neither the replaced area mask nor the hidden cell's own observation.

The network learns a static weight for each pair of cells from healthy associations and the distance between the two cells relative to the image dimensions. It receives no product names or part coordinates. The weights do not depend on the defect in a particular query. We train on four products and rotate the fifth out of training. Each product supplies its own healthy reference bank.

We compare three neural versions.

- Previous attention trained on unmodified comparisons, without distance as an input.
- The same task with the new distance input.
- The new distance input and training on grouped replacements.

We also shift the learned weight rows by half the grid, then exclude the target again. This tests whether the assignment to a particular target matters.

## How to reproduce

Set the roots array to the juice_bottle, breakfast_box, screw_bag, pushpins and splicing_connectors directories in that order.

```bash
python -m normal_parts.site_grouped_check "${roots[@]}"
python -m normal_parts.site_grouped_check "${roots[@]}" --scale-control
python -m unittest tests.test_site_grouped
```

The first command reports equal weighting, a fixed five by five exclusion, previous attention, the distance input alone, grouped training and the shifted control. Each neural version uses seeds 42 and 7. The second keeps the first column and replaces the second with uniform attention on standardized distances. It removes the division by each source cell's normal variation from all neural retrieval weights.

Each synthetic evaluation uses 8,192 new comparisons on the excluded product, with oval replacements instead of rectangles. The three rows give squared error, agreement with the original reference preference and weight assigned within the surrounding five by five window. Ties count as half. For this calculation we convert retrieval weights to coefficients on standardized distance differences and normalize them to sum to one.

The real evaluation chooses 16 healthy references for each cell and scores the average distance to the four closest local matches. We measure how much of the marked area falls within the highest-scoring 26 of 256 cells and average over individual logical photos. This fixed-area recall is separate from the main detector's Dice.

## What improved

Each pair gives seeds 42 and 7. The synthetic measure is the percentage of times the original hidden cell's preferred reference was predicted correctly after an oval change. It does not measure how often a defect was detected.

| Product excluded from training | Previous attention | Grouped training |
|---|---:|---:|
| Juice bottle | 68.43 / 68.44 | 73.42 / 73.47 |
| Breakfast box | 58.87 / 58.83 | 60.64 / 60.68 |
| Screw bag | 58.98 / 58.95 | 59.96 / 60.21 |
| Pushpins | 59.58 / 59.56 | 60.85 / 60.72 |
| Splicing connectors | 62.07 / 62.06 | 65.77 / 65.76 |
| Mean | 61.59 / 61.57 | 64.13 / 64.17 |

Mean squared prediction error fell from 0.825 and 0.826 to 0.730 in both runs. The network put 29.37% and 27.29% of its weight in the five by five neighborhood, down from 58.11% and 58.07%. Adding distance alone raised the nearby share to 70.63% and 66.69% and produced only 60.52% and 61.22% reference agreement. The new training exercise changed how the network uses proximity.

## Real logical localization

| Product | Equal weighting | Previous attention | Grouped training |
|---|---:|---:|---:|
| Juice bottle | 66.14 | 64.20 / 64.23 | 66.23 / 65.80 |
| Breakfast box | 33.12 | 28.32 / 28.24 | 29.25 / 28.63 |
| Screw bag | 18.21 | 20.48 / 19.99 | 20.19 / 20.04 |
| Pushpins | 30.53 | 30.31 / 30.05 | 30.43 / 30.40 |
| Splicing connectors | 32.61 | 26.11 / 26.13 | 29.13 / 28.85 |
| All 561 photos | 37.32 | 35.39 / 35.22 | 36.57 / 36.27 |

Grouped training improved the neural results by 1.18 and 1.04 percentage points overall, with the largest gains on connectors. The distance-only neural control scored 35.24% and 35.17%. The fixed exclusion scored 37.29%.

Shifting the learned weights to the wrong targets reduced synthetic agreement to 55.24% and 55.36%, yet real recall was 36.51% and 36.57%. This is evidence that the method learned to recover the hidden preference on simulated changes. The real improvement may come from spreading the weights more widely. There is no consistent real advantage over shuffled attention or equal weighting.

Using standardized distances for uniform attention gave 36.97% real recall. Removing the variation adjustment from grouped attention gave 36.59% and 36.32%. The choice of scale did not reverse the result. The main detector remains unchanged. These comparisons used a familiar development benchmark and do not establish blind generalization.
