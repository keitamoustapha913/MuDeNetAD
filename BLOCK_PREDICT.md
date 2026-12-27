# Predicting related regions together

A label can look internally consistent on the wrong bottle. A predictor that sees almost the entire label can fill in one hidden patch without consulting the liquid. We tested hiding whole groups of patches to make that shortcut harder.

Each photo gives a 16 × 16 grid of color means and standard deviations. For each pair of cells we measure how closely their six channels vary together across normal photos, counting both positive and negative associations. We cluster by average linkage into 16 groups. The largest breakfast-box group covered 121 of 256 cells. Several groups contained only one cell. A second version recursively splits the cells at the median along the leading axis of their centered similarity matrix. That produces 16 groups of 16 cells each.

For each group a ridge regression predicts all its cells from the other cells. The inputs exclude every target cell. We repeat the procedure with shuffled memberships preserving group sizes and with fixed four-by-four squares. The position control uses each cell's ordinary mean. For every method, 64 additional good photos supply a regularized covariance of prediction errors at each cell. We measure the joint deviation of its six channels using this covariance.

A shared convolutional network sees the resulting maps and learns to outline artificial rectangular replacements on another 96 normal photos per product. The training photos before those two subsets supply the original regressions. All five products follow the same procedure. We use the [inventory alarm](BAG_SHIFT.md) and its maximum normal validation score for every method, so the alarm flags the same 25 of 575 healthy photos throughout.

## What changed on real logical defects?

A point hit means that the center of the highest scoring cell lies inside the annotation, regardless of the alarm. The proposal includes pixels above half the peak. Mean Dice averages the 561 logical examples within each product and then weights the five products equally. A rejected proposal scores zero in the final column. Pairs are seeds 42 and 7.

| Decoder inputs | Point hits | Proposal Dice | Mean Dice after alarm |
|---|---:|---:|---:|
| Position | 272 / 274 | 27.23 / 25.75 | 15.64 / 14.87 |
| Fixed squares | 277 / 283 | 22.91 / 22.96 | 12.28 / 12.45 |
| Shuffled groups | 273 / 280 | 22.77 / 22.55 | 12.45 / 12.39 |
| Learned groups | 272 / 285 | 21.36 / 21.29 | 11.61 / 11.55 |
| Balanced shuffled groups | 278 / 285 | 23.16 / 23.16 | 12.74 / 12.68 |
| Balanced learned groups | 274 / 271 | 22.73 / 22.51 | 12.47 / 12.29 |
| All four maps | 290 / 290 | 25.92 / 25.72 | 14.63 / 14.78 |
| All four with balanced groups | 290 / 286 | 25.85 / 25.90 | 14.49 / 14.73 |
| Fixed squares without decoder | 269 | 27.94 | 15.84 |

Balancing improved the learned-group decoder's mean Dice in both runs. Shuffling still did slightly better. These groups lack evidence of semantic identity. The four-map decoder points inside more defects than position alone, but loses area overlap. On bottles its proposal Dice of 47.92% and 48.90% fell to 20.99% and 22.84% after the inventory alarm. On screw bags proposal Dice was only 5.49% and 5.00% even before that alarm. The location model struggles with freely moving components.

## Reproduction

Pass the five dataset paths in the Bash array `roots`. The two archives contain aggregate results, including the decoder trained on the other four products at seed 42. The held-out product still provides its own normal statistics. The replay checks image AUROC and false alarms against the previous inventory experiment. Design decisions used benchmark feedback.

```bash
python -m normal_parts.block_predict_check "${roots[@]}"
python -m normal_parts.block_predict_check --balanced "${roots[@]}"
python -m normal_parts.block_predict_results
```
