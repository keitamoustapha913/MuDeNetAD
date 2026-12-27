# Finding narrow cracks on a moving background

Inspecting the 34 and 36 missed damaged boxes in the [previous audit](COUPLING.md) revealed two tray cracks. Both were the strongest local dark lines in their respective photos. A normal food edge on validation box 018 scored higher than either. Lowering the threshold would also admit ordinary changes in the tray contents.

## Shared experiment

We applied the same procedure to all five collections. Each collection provides a mean color image and normal ranges for brightness and narrow dark detail at each position. The dark detail measure uses a seven-pixel morphological closing minus the observed brightness. We compare this detail with the normal range and downweight places where brightness fluctuates. We take up to 12 separated peaks per image.

A narrow shadow tends to shift the three color channels together. A food piece moving onto the tray can change the relative strength of those channels. We subtract the normal mean color at each pixel and measure how far each channel's change is from the average change. We divide the local detail score by this color discrepancy plus two. A second score divides the result by the mean absolute brightness change plus 20. This reduces responses to broad dark changes, including a printed mark on damaged box 059 that was far from the annotated damage.

For the neural comparison we sample normal peaks and random locations from every third training photo. We augment a copy of each crop with a thin curved shadow of random depth, width and angle while holding the color discrepancy fixed. A shared network with two hidden layers learns from 12 local measurements. Each start uses 800 batches of 256 examples. Real defects enter only during evaluation and retrospective analysis.

We calibrate each score on the highest response among good validation photos for that collection. Existing predictions take priority. For a selected location, the detector follows connected dark detail within a 25-pixel window and expands the result. The margin, normalization constants and outline settings are hand-designed and influenced by benchmark inspection.

## Selection and evidence

The retained rule requires the color-adjusted score to exceed twice its normal validation maximum and the brightness-adjusted score to exceed its own normal maximum. It uses a six-pixel margin around connected detail. At this setting adding a positive network score made no difference, so the deployed check uses only normal statistics. We retain the network for comparison. These two examples provide no evidence that the new network learned better reasoning.

| Damaged box | Marked pixels | Predicted pixels | Overlap | Dice |
|---|---:|---:|---:|---:|
| 000 | 352 | 227 | 200 | 69.08% |
| 003 | 363 | 335 | 248 | 71.06% |

A separate direct prediction run fit the reference and thresholds from normal boxes and matched these counts. No additional previously empty box prediction changed. This experiment used benchmark feedback and needs independent evaluation.

## Five-product comparison

Only the two cracks changed in either run across 1,568 photos. Mean structural Dice on boxes rose from 45.46% to 47.02% and from 42.70% to 44.25%. Across all collections 54 and 56 physical defects still had zero overlap. All 15 pooled targets passed in each run.

The color adjustment alone also selected the unrelated mark on 059. Requiring both adjustments with a multiplier of 1.5 added one good-photo alarm per run. Multipliers of 2 and 2.5 produced identical predictions. Without expanding the thin connected lines, only 48 of the 715 marked pixels overlapped. A three-pixel margin covered 232, and six pixels covered 448. The choice of margin affects the apparent gain substantially.

## Reproduce

From the repository root in the vision environment, the first two commands replay the stored evidence. The final commands regenerate it from all five collections.

```bash
python -m normal_parts.hairline_results
python -m normal_parts.five_product_audit
python -m unittest tests.test_hairline

out=$(mktemp -d)
roots=("$HOME/Downloads/juice_bottle" .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
python -m normal_parts.hairline_check "$out" "${roots[@]}"
python -m normal_parts.hairline_results "$out"
```
