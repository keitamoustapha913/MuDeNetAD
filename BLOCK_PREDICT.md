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

## Does the alarm discard correct outlines?

We retrained the networks and tested three ways to raise an alarm from the spatial map itself. Each uses the maximum score across normal validation photos as its cutoff. The outlines and strongest points stay fixed. Removing the learned group channel from the four-map network reduced point hits from 290 / 290 to 279 / 278. It changed mean logical Dice with the inventory alarm from 14.63 / 14.78 to 14.47 / 14.30. This small contribution depends on the other inputs.

| Alarm on the four-map network | Mean logical Dice | Misses out of 561 | False alarms out of 575 |
|---|---:|---:|---:|
| Inventory | 14.63 / 14.78 | 372 / 374 | 25 / 25 |
| Highest cell | 9.63 / 13.20 | 469 / 423 | 9 / 15 |
| Average of highest eight cells | 12.09 / 15.13 | 438 / 399 | 8 / 15 |
| Average of all cells | 14.11 / 14.97 | 409 / 401 | 23 / 14 |

Using the full-map average helped bottles and pushpins in both runs but lost many connector defects. For a joint score we take logs, subtract the normal validation mean of each score and divide by its normal standard deviation. We compare the sum, maximum and minimum of the two standardized scores. For each combination the highest combined validation score is again the cutoff.

The following commands train twice. The second run stores scores and per-image overlap counts so alternative alarm rules can be checked without repeating model inference. The replay verifies both single-score controls against the first run.

```bash
python -m normal_parts.block_alarm "${roots[@]}"
python -m normal_parts.block_alarm_results
python -m normal_parts.block_alarm --records "${roots[@]}"
python -m normal_parts.block_joint
```

## Joint alarm results

Both repeated single-score controls matched exactly for all ten maps and five products. All rows use the same test split and report logical metrics. Held-out training omits one product at a time from the neural weights while retaining its normal reference photos.

| Method | Mean image AUROC | Mean Dice | Complete misses | Good photos flagged |
|---|---:|---:|---:|---:|
| Four maps, inventory | 77.32 / 77.32 | 14.63 / 14.78 | 372 / 374 | 25 / 25 |
| Four maps, sum | 78.18 / 79.20 | 15.99 / 16.62 | 364 / 358 | 35 / 33 |
| Four maps, maximum | 78.55 / 79.45 | 17.42 / 17.77 | 344 / 343 | 32 / 30 |
| Four maps, minimum | 73.43 / 75.11 | 13.50 / 14.04 | 403 / 400 | 38 / 41 |
| Held out, inventory | 77.32 / 77.32 | 14.74 / 15.19 | 376 / 374 | 25 / 25 |
| Held out, maximum | 77.94 / 78.54 | 16.95 / 17.94 | 353 / 346 | 29 / 29 |
| Fixed squares without decoder, maximum | 79.79 | 19.19 | 334 | 33 |

The maximum rule reduced complete misses in both seeds, including on held-out products, at the cost of more false alarms. Fixed squares still had the highest mean Dice in the table. The main inspector is unchanged.

## What limits further gains?

Before the inventory alarm, 95 / 112 of the four-map proposals had zero overlap. The alarm rejected another 277 / 262 that touched the defect. Even accepting all proposals would give only 25.92% / 25.72% mean Dice. A small overlap alone can be misleading.

For each photo with predicted area P and annotated area T, even perfectly placing P pixels can score at most 2 min(P,T) / (P+T). We compute this bound on proposals before the alarm. Truth enters only the evaluation.

| Product | No overlap | Rejected overlaps | Mean upper bound at current area | Median predicted / annotated area |
|---|---:|---:|---:|---:|
| Breakfast box | 9 / 16 | 24 / 18 | 67.80 / 63.39 | 0.56 / 0.45 |
| Juice bottle | 0 / 1 | 80 / 79 | 54.31 / 56.56 | 0.46 / 0.48 |
| Pushpins | 24 / 25 | 47 / 46 | 51.41 / 47.94 | 0.65 / 0.51 |
| Screw bag | 55 / 62 | 78 / 72 | 46.51 / 45.05 | 1.12 / 0.96 |
| Splicing connectors | 7 / 8 | 48 / 47 | 41.88 / 39.80 | 0.29 / 0.27 |

For bottles and connectors the proposal often finds the right location but covers too little of it. A useful next test would learn the extent of a changed component from normal examples. For bags, 50 proposals per seed were less than half the marked size while 38 / 39 exceeded twice its size. Uniform expansion would amplify some of those errors. Bags also require better localization of freely moving parts.
