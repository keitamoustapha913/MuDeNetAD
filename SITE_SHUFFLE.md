# Does a patch look wrong everywhere?

A white divider can look unusual when the tray moves. A crack across that divider can change which colors and textures appear together. We tested whether learning those relationships from healthy photos could separate physical damage from ordinary movement.

## Training without defect labels

We ran the same procedure separately on each of the five healthy collections. The network receives a patch's color, differences between color channels, local brightness variation at three scales and position. It learns to distinguish real combinations from ones made by shuffling either texture or position among patches. This training task needs no examples of damage, product names or supplied component boundaries.

When the previous detector leaves a photo unmarked, we score each patch and smooth the scores over four window sizes. For each size we compare the peak with the highest peak in healthy validation photos. Three sizes must exceed their limits. The peaks can be in different locations.

## Why check other positions?

Requiring three votes alone still added 12 and 6 healthy pushpin warnings. Pooled structural Dice on pushpins fell to 56.64% and 72.41%. Several peaks landed on ordinary tray dividers.

We kept the patch appearance fixed and asked the network to score it at 49 possible positions. We keep the warning only when the mean score around the peak exceeds log(3) at every position. This is a threshold on the synthetic classification task. It does not estimate a probability of actual damage.

The position check cleared the added healthy warnings. It also discarded a useful screw bag prediction in the first run. A real problem that looks ordinary elsewhere may need a separate placement check.

## Results

| Previously missed photo | Dice with seed 42 | Dice with seed 7 |
|---|---:|---:|
| Breakfast box 003 | 72.86% | 77.34% |
| Breakfast box 018 | 85.52% | 85.96% |
| Splicing connector 012 | 36.90% | 34.05% |

We trained the patch network twice for each product and seed. The validation limits and score maps matched exactly across the 609 and 615 previously empty predictions. Overall pooled structural Dice rose from 86.22% to 86.41% and from 86.01% to 86.20%.

Only these three photos changed in each run. The connector prediction still missed most of the marked area. No logical predictions changed. The largest areas of faint material between pieces of fruit remained difficult.

The model learns relationships between patch features. People still chose those features, the voting rule, the location check and how to outline a warning. The experiment followed inspection of benchmark failures and uses cached predictions from prior stages. An independent evaluation remains necessary.

## Reproduction

Compare step_learned, shuffle_any, shuffle_pair, shuffle_three and shuffle_location. The first three shuffle variants require one, two or three votes. Only the final variant also checks other locations.

```sh
python -m unittest tests.test_site_shuffle
python -m normal_parts.site_correspond_gate_check "$JUICE" "$BREAKFAST" "$BAGS" "$PINS" "$CONNECTORS" --shuffle
```
