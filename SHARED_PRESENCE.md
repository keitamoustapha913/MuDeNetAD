# Can an apparently full compartment be missing a material?

After the [cell experiment](SHARED_CELLS.md), breakfast boxes accounted for 4.90 / 6.04 million incorrect logical pixels including false alarms. This was the largest contribution in both runs. The previous model sometimes highlighted most of the box and missed substitutions inside full compartments. We tested whether learning separate material regions and checking for missing appearances reduces both errors.

## Normal-only learning

We ran the same recurring color region search on each collection. Only breakfast boxes produced at least two large regions. The [existing partition learner](REPEATABLE.md) split one further by predicting consistent visual differences between healthy photographs. Its core detector compares the mean and spread of appearance features inside each region to healthy references and marks the entire region on a warning.

When that detector is silent, the new [presence check](normal_parts/shared_presence.py) examines each learned region. A small network assigns patches to eight soft color groups. It learns representative colors from healthy training photos and favors balanced use of the groups. We compare three training objectives.

- Plain uses reconstruction and balance alone.
- Present also rewards finding at least one convincing example of each group among 128 patches sampled from each healthy photo.
- Shuffle applies the same reward after redistributing patches among photos.

We average the assignments over seven-by-seven neighborhoods on the reduced grid. For each group we measure the average squared local response. A shortage is a response below half the minimum observed across healthy training and validation photos. Following the [earlier ingredient check](INGREDIENT.md), we require a typical group to dominate a neighborhood before using this rule. The median peak across healthy photos and then groups must exceed 0.5. The three region scores were 0.984, 0.681 and 0.434 at seed 42, and 0.990, 0.639 and 0.431 at seed 7. The last region caused all additional healthy alarms without this check.

## Breakfast boxes

Numbers show seeds 42 / 7. Hits require at least one correct pixel on a logical defect. There were 83 logical cases, 90 physical cases and 102 healthy photos.

| Detector | Logical Dice | Mean logical Dice | Hits | Healthy alarms |
|---|---:|---:|---:|---:|
| Previous | 52.79 / 49.50 | 36.08 / 39.20 | 47 / 54 | 3 / 4 |
| Core regions only | 72.03 / 72.40 | 58.63 / 58.96 | 66 / 66 | 1 / 1 |
| Present without region check | 74.82 / 70.14 | 67.59 / 68.10 | 75 / 75 | 3 / 15 |
| Plain with region check | 75.32 / 76.22 | 66.60 / 68.10 | 74 / 75 | 1 / 1 |
| Shuffle with region check | 75.32 / 76.54 | 66.60 / 69.07 | 74 / 76 | 1 / 1 |
| Present with region check | 75.70 / 76.22 | 67.59 / 68.10 | 75 / 75 | 1 / 1 |

The main gain came from learning regions. A shortage check recovered nine additional logical cases per run. The intact grouping objective did not consistently beat the controls. Removing the half-minimum margin raised hits to 78 / 80 and healthy alarms to 3 / 7. The retained margin preserved core structural Dice at 51.12 / 52.19. Combined Dice reached 69.03 / 69.76. The box targets remain unmet.

## Five-product replay

Where regions qualified, we used the new output even when empty. The [report](normal_parts/shared_presence_report.py) reuses the other four products' counts. We compared decisions on this benchmark during development, so this is a retrospective experiment. Eligibility, region size cutoffs, group count and decision rules are still engineered. Transfer of the presence check to other products is unproven.

| Metric | Before | After |
|---|---:|---:|
| Logical Dice | 63.34 / 61.73 | 68.95 / 68.49 |
| Mean logical Dice | 44.85 / 45.89 | 49.51 / 50.16 |
| Structural Dice | 31.71 / 22.36 | 34.90 / 30.00 |
| Combined Dice | 59.09 / 55.82 | 63.99 / 63.94 |
| Logical overlaps / 561 | 365 / 369 | 393 / 390 |
| Healthy alarms / 575 | 14 / 24 | 12 / 21 |

## Reproduce

Run from the root in the vision environment. The archive stores counts for disjoint masks and decisions at the two tested margins. The live comparison refits just the selected model and checks each photo's pixel counts. Equal counts cannot prove mask identity.

```bash
set -o pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
roots=(~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
python -B -m normal_parts.shared_presence_check "${roots[@]}" | gzip -9n | base64 | cmp - shared_presence.txt
for seed in 42 7
do
    python -B -m normal_parts.shared_presence_live "$seed" "${roots[@]}" || exit 1
done
python -B -m normal_parts.shared_presence_report
python -B -m unittest tests.test_shared_presence
```
