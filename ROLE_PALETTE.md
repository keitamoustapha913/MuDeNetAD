# Which pixels belong to a component?

A network can count the pins in every good tray correctly and still highlight far too much of a damaged tray. In one run, the network treated a median of 44,060 pixels on a good validation photo as pin material. In the first two runs it selected only 20,509 and 20,699. All six runs had zero count errors on good validation trays. Counting could not expose the problem.

We checked the original counting stage against the [full inspector with size limits](THIN_PARTS.md#six-complete-reruns-with-the-component-size-limit). On the weakest run, seed 23, the two stages had the same area and overlap counts on 90 of 91 logical defects. On one tray with 29,944 marked pixels, the count model highlighted 71,475 pixels, of which 27,928 were correct. Most of the excess area was already present before the final shape checks.

## Selecting a color model from good images

For each start we kept the discovered landmarks fixed and trained three small networks using consecutive seeds. Each network learns to distinguish colors sampled near the discovered centers from colors sampled across the image. We also tried the median of the three outputs for each color.

A good color model should recognize pixels near the centers without claiming too much of the rest of the photo. We tested two ways to rank the four candidates on the same good validation images.

* **Probability loss** penalizes low probabilities near centers and high probabilities across the whole image using logarithmic loss.
* **Decision loss** adds the fraction of samples near centers missed by the model to the fraction of the whole photo it selects. It uses the same 0.5 cutoff as the original component counter.

The whole photo includes some foreground. Neither score uses human labels, product coordinates or test photographs. Both criteria are designed by hand. If the proposed model cannot separate normal and doubled counts, the fit falls back to the original network.

## Counting stage alone

| Start | Original logical Dice | Probability loss | Decision loss | Selected validation pixels, median |
|---|---:|---:|---:|---:|
| 42 | 88.21% | 81.35% | 88.21% | 20,509 |
| 7 | 87.80% | 87.80% | 87.80% | 20,699 |
| 13 | 88.08% | 88.08% | 88.08% | 20,707 |
| 17 | 86.73% | 86.72% | 87.06% | 23,024 |
| 23 | 75.37% | 88.27% | 88.27% | 20,429 |
| 31 | 87.24% | 87.41% | 87.54% | 20,799 |

The decision loss kept the original model at starts 42, 7 and 13. It chose the second network for 23 and the third for 17 and 31. Every chosen model touched all 91 logical defects. Probability loss picked a model covering 43,779 validation pixels at start 42, reducing logical Dice by almost seven points. The decision loss was tested after observing that regression. These are retrospective comparisons on the same benchmark. The networks in neighboring runs can share training seeds.

## Reproduction

Set ROOT to the pushpin dataset. Use separate existing output directories and repeat the commands at seeds 42, 7, 13, 17, 23 and 31.

```sh
python -m normal_parts.role_diagnostic SEED ROOT ORIGINAL
python -m normal_parts.role_palette SEED ROOT SOFT
python -m normal_parts.role_palette SEED ROOT HARD --hard
python -m normal_parts.repeated_inspector_check SEED ROOT FULL --palette-hard
```

The first three studies are grouped by seed in `normal_parts_role_diagnostic.json.xz`, `normal_parts_role_palette.json.xz` and `normal_parts_role_hard.json.xz`. Run `python -m normal_parts.role_palette_results` for the counting-stage comparison. The full experiment selects a palette only when the shared composition model reaches the repeated-component path. The other paths retain their existing learning procedures.

## Full retraining

We retrained the shared inspector at all six starts using decision loss. Three starts kept their original model and reproduced all 930 corresponding per-photo counts. In total the audit pairs 1,860 evaluations with the previous full runs. It checks area and overlap counts, which do not prove pixel identity.

| Start | Logical Dice | Combined Dice | Structural Dice before | Structural Dice after | Structural misses after | False alarms after |
|---|---:|---:|---:|---:|---:|---:|
| 42 | 88.21% | 88.17% | 85.23% | 85.23% | 0 | 0 |
| 7 | 87.80% | 87.76% | 85.09% | 85.09% | 0 | 0 |
| 13 | 88.06% | 87.98% | 80.52% | 80.52% | 4 | 2 |
| 17 | 87.06% | 86.90% | 76.68% | 75.34% | 10 | 0 |
| 23 | 88.22% | 88.16% | 47.80% | 83.98% | 0 | 0 |
| 31 | 87.54% | 87.47% | 83.93% | 83.11% | 5 | 0 |

All six fits touched every logical defect. At start 23 the change recovered the four missed logical defects and all 11 previously missed damaged trays. It also improved mean Dice per damaged photo from 59.39% to 78.66%. Resampling whole photos 5,000 times gave a 95% interval of +25.71 to +45.13 points for its structural Dice change. This result is specific to a failure investigated during development.

At start 17 we lost three previously detected defects and recovered two. At start 31 structural Dice dropped by 0.82 points. The improvements in validation loss at those starts were about 0.00055 and 0.00102, compared with 0.09719 at start 23. Even a small change in the foreground model can affect later estimates of component shape.

All 20 three-model median combinations passed logical and combined localization. Structural Dice ranged from 82.83% to 85.19%, with only two combinations above 85%. The fixed group 17, 23 and 31 reached 83.46% and missed two damaged trays. Run `python -m normal_parts.palette_progress` to check the full reports in `normal_parts_palette_live.json.xz`.

## When should we keep the original model?

As a follow-up we refit the four candidates at all six starts and measured the decision loss separately for each of the 69 good validation photos. All 24 average losses matched the earlier reports exactly. We tried a one-standard-error rule. Keep the original unless the drop in average loss exceeds the standard error of the best candidate's loss across photographs. This is a conservative selection heuristic, not a significance test.

| Start | Reduction in validation loss | Standard error | Decision |
|---|---:|---:|---|
| 17 | 0.00055 | 0.00195 | Keep original |
| 23 | 0.09719 | 0.00185 | Switch |
| 31 | 0.00102 | 0.00191 | Keep original |

The other three starts already preferred the original. We replayed the choice using the corresponding complete fit for each start. All six individual runs clear the logical and combined targets. Relative to always choosing the lowest loss, individual structural Dice returns to 76.68% at 17 and 83.93% at 31 while retaining 83.98% at 23. The two restored runs also give up 0.33 and 0.29 points of logical Dice respectively. For the median of 17, 23 and 31, structural Dice falls from 83.46% to 81.88% and complete structural misses rise from two to five. Only two of 20 triples still pass the structural target.

This comparison reuses complete predictions selected at the run level. We designed the criterion after reviewing the six fits. Fresh training starts 101, 202 and 303 are a separate check on the same benchmark. The rule only assesses the color model, and downstream stages have their own sources of variability.

Run `python -m normal_parts.palette_uncertainty SEED ROOT OUTPUT` at each of the original six starts to regenerate per-photo validation losses. Run `python -m normal_parts.uncertainty_results` for the replay and `python -m normal_parts.repeated_inspector_check SEED ROOT OUTPUT --palette-stable` for a new fit.

## Three fresh paired starts

We chose starts 101, 202 and 303 before seeing their test results and retrained the full inspector twice per start. Each pair used the same starting seed, once with the original component colors and once with the one-standard-error selection rule. These are fresh restarts on the same photographs. This checks sensitivity to training randomness and leaves generalization to new data open.

| Start | Logical before → after | Structural before → after | Combined before → after | Damaged trays missed before → after |
|---|---:|---:|---:|---:|
| 101 | 79.71% → 87.74% | 59.23% → 84.34% | 79.44% → 87.69% | 15 → 1 |
| 202 | 74.08% → 86.54% | 60.34% → 83.63% | 73.88% → 86.51% | 10 → 2 |
| 303 | 80.76% → 88.21% | 53.22% → 82.49% | 80.34% → 88.14% | 18 → 4 |
| Median area | 80.03% → 87.74% | 57.87% → 84.33% | 79.73% → 87.69% | 15 → 0 |

All three starts improved on all three pooled metrics. None passed 85% structural Dice. Across 5,000 resamples of the good and physically damaged photographs, the 95% intervals for the structural gains were +17.32 to +33.34, +17.35 to +29.13 and +20.81 to +37.63 points respectively. No previously detected physical defect lost all overlap.

The new fits each flagged one good tray. They missed one, three and two logical defects respectively. They all missed the same logical case, 046. The median-area combination flagged no good trays and missed that one logical defect. Mean structural Dice per damaged photo was 79.40% for the median-area combination.

Repeat `python -m normal_parts.repeated_inspector_check SEED ROOT OUTPUT` with `--local-traces` and `--palette-stable` in separate directories for these three seeds. Run `python -m normal_parts.fresh_palette` for the paired audit of 1,860 evaluations from the two grouped archives.

### Why did all three starts miss tray 046?

Run `python -m normal_parts.linked_results` to compare the inventory, texture and final warnings. The inventory stage covered 12,063 to 12,128 of the 12,303 marked pixels. Each final warning covered zero. An unrelated texture warning replaced the warning about the empty slot. Across the three starts, all six complete logical misses had overlap at the inventory stage.

The experimental `--linked-count` option preserves a count warning when the final warning matches the preferred raw texture replacement, has no color alternative and is completely separate from the count warning. Overlapping warnings keep the existing decision because a foreign object can also change the count. The stage comparison motivated this rule. Its effect on other trays requires full reruns.

### Five complete linked-count runs

We compared 310 photos at each of five training starts. The integrated `--linked-count` pipeline uses the lowest validation decision loss through the abundance inspector. The earlier three extra fits used the one-standard-error rule. Both rules chose the same candidate for these starts. These rules can differ on other starts.

| Start | Logical Dice before → after | Complete logical misses before → after | Combined Dice after | Structural Dice after |
|---|---:|---:|---:|---:|
| 42 | 88.21% → 88.21% | 0 → 0 | 88.17% | 85.23% |
| 7 | 87.80% → 87.80% | 0 → 0 | 87.76% | 85.09% |
| 101 | 87.74% → 88.01% | 1 → 0 | 87.96% | 84.34% |
| 202 | 86.54% → 87.56% | 3 → 0 | 87.52% | 83.63% |
| 303 | 88.21% → 88.51% | 2 → 0 | 88.43% | 82.49% |

The six changes involved four trays. The inspector recovered 046 in all three extra runs, 078 and 084 at start 202 and 008 at start 303. All six new records matched the standalone inventory stage. The other 1,544 evaluations retained the same marked area, overlap and predicted area. This checks counts without establishing exact mask identity. A partial error on 075 at start 202 remains. Each extra fit still flagged one good tray.

Choosing the median-area prediction among the extra fits gave 87.99% logical, 84.33% structural and 87.94% combined Dice with zero complete misses and no alarms on good trays. Each of the 91 logical defects had some overlap in all five individual fits. We used these same benchmark failures to develop the correction, so the results measure a retrospective improvement.

Run `python -m normal_parts.repeated_inspector_check SEED ROOT OUTPUT --linked-count` at each listed start. Run `python -m normal_parts.linked_progress` to verify the two grouped archives against the previous fits and inventory records.
