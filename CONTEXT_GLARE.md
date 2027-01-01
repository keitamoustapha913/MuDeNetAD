# Distinguishing bright material from ordinary reflections

The [color inspector](CONTEXT_PALETTE_MERGE.md) missed or partly outlined two reflective objects in pushpin photos 051 and 054. Both contained more than 90 working pixels whose darkest channel exceeded 200. No healthy validation photo had more than six such pixels. That observation motivated a brightness experiment. The number 200 is a diagnostic only.

## Training and controls

For each of the five products we used the same algorithm with healthy training and validation images resized to a long edge of 320 pixels. The minimum of the three color channels measures how bright a pixel is across all channels. We measured this at the pixel itself and averaged over windows of width 3, 7 and 15. We artificially increased brightness in the training measurements, reducing the effect in windows larger than a randomly chosen patch. A network learned to distinguish the altered measurements from healthy ones. We also tested a simple control that scores only the seven-pixel window average.

For either score we looked for connected regions above the 99.5th percentile of healthy validation scores. The same region must exceed the highest validation peak and the largest validation sum above the cutoff. The learned score alone raised 25 and 29 false alarms on 138 healthy pushpin photos at seeds 42 and 7. The control raised 25. Putting those predictions ahead of component warnings would overwrite useful results.

## Calibrating on all available healthy photographs

We then measured the maximum brightness in every healthy training and validation photograph at each scale. We tested the largest such maximum and a stricter threshold that adds half the distance from the median maximum to the largest. We compared requiring unusual brightness in the seven-pixel window with requiring it at all four scales at the same location within the warning. A uniform increase in lighting can affect an entire scene. A region can also contain one very bright pixel surrounded by ordinary material.

The thresholds, window sizes and choice of experiments were informed by development errors. Test masks were used only for evaluation in the scripts. The experiment is retrospective.

## What improved?

A single seven-pixel brightness limit with the extra margin left all healthy pushpins clear but still produced 65 warnings. Only two physical warnings overlapped the actual damage. This illustrates why healthy false alarms alone are an insufficient check. A wrong warning on a damaged photo can displace a useful prediction.

Requiring all four scales at one location isolated exactly photos 051 and 054. The two thresholds agreed. The table gives pixel counts after this check. Each cell reports correctly covered defect pixels divided by all highlighted pixels.

| Photo | Annotated pixels | Seven-pixel control | Network seed 42 | Network seed 7 |
|---|---:|---:|---:|---:|
| 051 | 968 | 657 / 736 | 587 / 596 | 529 / 540 |
| 054 | 985 | 638 / 696 | 584 / 588 | 551 / 552 |

The networks highlighted fewer healthy pixels but missed more material. We replayed each nonempty warning ahead of the previous pushpin inspector using the recorded pixel counts. The control produced the highest structural Dice at both seeds.

| Bright review | Structural Dice | Mean structural Dice per damaged photo | Damaged photos with overlap |
|---|---:|---:|---:|
| None | 68.189 / 68.883% | 51.108 / 52.252% | 54 / 57 |
| Neural | 69.711 / 69.232% | 52.137 / 52.434% | 55 / 57 |
| Seven-pixel control | 69.836 / 69.558% | 52.183 / 52.572% | 55 / 57 |

The control preserved logical Dice at 93.386 / 93.367% and combined Dice reached 93.057 / 93.036%. No healthy pushpin triggered the four-scale review. These are counts from separate runs. The default inspector and [hybrid results](FIVE_PRODUCT_PROGRESS.md) are unchanged.

## Why did the same rule stay silent elsewhere?

In each other product category at least one healthy pixel already had all three channels at 255. Requiring a brighter pixel makes the four-scale test impossible. Silence here provides no evidence of successful inspection.

We repeated the comparison after skipping any scale whose healthy maximum reached 1.0. With the maximum threshold the control then reached two logical breakfast box defects, 033 and 034, but no additional physical defects. Both neural fits still warned only on the two pushpin images. The extra margin can itself exceed 1.0, so that variant can still be silent by construction. The experiment supports using the control for this particular error on pushpins. It provides no evidence of a general improvement across products or of a benefit from the neural model over the control.

## Reproduction

Run in the vision environment from the repository root. In the audit output model 0 denotes the control. The other model numbers are neural training seeds.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
roots=(~/Downloads/juice_bottle .artifacts/cross/breakfast_box .artifacts/cross/screw_bag .artifacts/five/pushpins .artifacts/five/splicing_connectors)
for root in "${roots[@]}"; do python -B -m context_glare_check "$root"; done | cmp - context_glare_results.txt
for mode in guard all usable
do
    args=()
    if [[ $mode != guard ]]; then args=("--$mode"); fi
    for root in "${roots[@]}"; do python -B -m context_glare_guard_check "$root" "${args[@]}"; done | cmp - "context_glare_${mode}_results.txt"
done
python -B -m context_glare_audit
python -B -m context_glare_guard_audit
python -B -m unittest tests.test_context_glare tests.test_context_palette_merge tests.test_context_palette tests.test_context_region tests.test_context_density
```
