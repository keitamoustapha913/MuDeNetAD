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

An exploratory follow-up fits both sides of simulated breaks through the learned shape. Generate candidates with `--stage cut` and run the integrated evaluator with `--cuts`. Another comparison feeds the network views of opposite ends of the same object with `--stage paired`.
