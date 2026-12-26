# What remains when a component breaks?

A tray can contain the expected number of objects even when a piece has snapped off. A second problem occurs when something with an unusual color has a familiar outline. The color warning may cover only a fraction of that object.

We used the normal training photographs to learn an intact outline. The detector finds isolated examples of similar size using the learned foreground colors, aligns their long axes and uses contrast near the ends to decide which way each example faces. Taking the median suppresses unrelated details. The procedure learns the outline without a supplied size, count or position. The two fits estimated 15 objects and typical body areas of 786 and 801 pixels.

The first check looks for one unusually small body when the number of bodies is normal. It rotates and shifts the intact outline until it covers the surviving material and matches nearby evidence of the thin extension. It highlights the missing area if the gap is deep enough. A separate check aligns the same outline with objects of unusual color. It takes precedence when very little normal material overlaps the proposed object. Other predictions fall back to the previous detector.

## Which step helped?

We applied each correction independently to the same previous predictions. Each cell gives structural Dice on the same development photographs.

| Correction | Seed 42 | Seed 7 |
|---|---:|---:|
| Previous detector | 69.11% | 66.47% |
| Neural completion alone at mass_0.3 | 65.48% | 58.77% |
| Unusual color and shape alone | 72.06% | 69.47% |
| Missing material alone | 74.05% | 71.39% |
| Both shape checks | 76.77% | 74.27% |

The neural comparison learned from artificial erasures. It sometimes interpreted foreign objects as partial components. At this setting it also reduced logical Dice in both runs. We kept it as an experimental control. The selected checks still rely on hand-designed alignment, thresholds and priority rules.

## Reproduction

Use an existing output directory per stage and repeat for seeds 42 and 7. ROOT contains the train, validation, test and ground truth folders. The evaluator reads defect annotations only after prediction.

```sh
python -m normal_parts.component_completion_check 42 ROOT NETWORK_DIR --stage network
python -m normal_parts.component_completion_check 42 ROOT MISSING_DIR --stage missing
python -m normal_parts.component_completion_check 42 ROOT TINT_DIR --stage tint
python -m normal_parts.repeated_inspector_check 42 ROOT LIVE_DIR --silhouettes
python -m normal_parts.component_completion_results
python -m normal_parts.silhouette_progress
```

The last two commands read the committed archives. Each archive groups the corresponding per-seed JSON reports under keys 42 and 7. The verification checks the selected route, actual defective area, correctly highlighted area and total predicted area on every photograph. Equal counts cannot establish identical mask locations. Other product paths reuse previous verified predictions.

## Verification

The two full fits reproduced all 620 expected records. Complete misses fell from 14 to 8 and from 16 to 11, with zero previously detected defects lost. Mean structural Dice per damaged photo rose from 60.88% to 68.93% and from 58.69% to 64.91%. Resampling whole photographs 5,000 times gave 95% intervals of +4.02 to +12.14 and +3.13 to +13.52 percentage points for the pooled gains. These describe sampling variation on the development set. They do not account for choosing the method after examining the benchmark.

A follow-up fits both sides of simulated breaks through the learned shape. Generate candidates with `--stage cut` and run the integrated evaluator with `--cuts`. Another comparison feeds the network views of opposite ends of the same object with `--stage paired`.

## When the intact outline fits backward

A broken body can fit the left or right end of an intact outline. To disambiguate, we simulated cuts from either end of the learned outline. The observed amount of remaining material sets the approximate cut position. We matched the remaining shape over rotations and translations and gave extra weight to visible evidence of the thin extension. When the end carrying that extension was absent we included it in the missing region.

| Virtual cut comparison | Seed 42 structural Dice | Seed 7 structural Dice |
|---|---:|---:|
| Intact fit | 76.77% | 74.27% |
| Virtual cuts without extension evidence | 78.17% | 76.47% |
| Weight 0.15, omit extension from prediction | 78.95% | 77.68% |
| Weight 0.30, include extension | 78.70% | 77.06% |
| Weight 0.15, include extension | 79.32% | 77.70% |

The shape of the surviving piece mattered more than enlarging the prediction. Giving the extension too much weight led to one additional complete miss at seed 7. We compared three weights and four extension widths on this benchmark before choosing the setting. The two runs share the same photographs and cannot establish performance on unseen products.

## Two exploratory checks

A large foreign object touching a normal component led to an oversized warning. We measured how far pixels of colorful material usually lie from the nearest edge in normal photographs. Requiring two color thresholds to agree on excessive thickness narrowed this warning. In replay, structural Dice rose to 80.93% and 79.52%. **Only one photograph changed in each run.** That gain vanishes if this photograph is removed.

We also trained a network that receives both ends of a component together, so a missing extension can be judged in context. We applied it only where there was no existing warning. At the maximum normal validation score it recovered zero and five damaged trays and added zero and four false alarms respectively. At the 90th percentile it flagged 12 and 17 good trays in total. These results are too variable to adopt that fallback.

Generate the thickness archive with `python -m normal_parts.part_thickness ROOT OUTPUT.json.xz`. The two paired runs use the same archive layout as the earlier stage checks. Run `python -m normal_parts.thickness_results` for the comparisons.

## Integrated virtual-cut verification

Run `python -m normal_parts.cut_progress` to compare the two integrated fits with the stage predictions. Both fits matched the repeated-object route and all three counts per photo over 620 evaluations. The virtual cuts alone added 2.55 and 3.43 percentage points of structural Dice. The paired 95% resampling intervals were +0.54 to +5.42 and +1.04 to +6.80 points. Mean structural Dice per damaged photo reached 71.40% and 68.22%. Eight damaged trays remained completely missed by both fits. They include missing or bent tips and broken rims.
