# Following a loose wire through a shadow

One disconnected wire was completely missed. Another triggered a warning across most of the connection. In both photos the loose end extended alongside the housing. The yellow wire became darker there, so a direct color comparison lost its tip.

## What the normal images teach

The [attachment model](normal_parts/shared_overrun.py) starts from the [learned pair and connection](SHARED_CONDUIT.md). It rescales the observed central color to the brightness of each pixel before comparing channels. It then finds narrow connected regions at both ends in coordinates aligned with the pair. The width check is important because some wires merge visually with a similarly colored housing.

For each end, positive distances point from the colored component center toward the other component. The model learns the median starting distance and the smallest healthy distance across the two ends. A one-radius margin allows ordinary variation. It only acts if one end extends beyond that limit and its partner stays within range.

A linear regression learns the sideways attachment offset from the other end. The coordinate axes reverse at the opposite end, so the slope is negative. The training sample contains 59 healthy pairs with usable observations at both ends out of the first 96 photos. The fitted slope was −0.972. The median start was 37 pixels and the cutoff after healthy validation was 12 pixels. The two unusual starts were −16 and −61 pixels.

The output covers the visible loose wire, its estimated path back to the attachment and the terminal window learned from healthy color variation. The search span, color filters and drawing procedure are engineered. This experiment adds a learned relationship to the existing hybrid inspector.

## Results

Both seeds now clear all three connector thresholds. The first number is seed 42 and the second is seed 7. Logical Dice stayed at 87.319 / 87.312% with zero alarms on 119 healthy connectors.

| Method | Structural Dice | Mean per damaged photo | Combined Dice |
|---|---:|---:|---:|
| Previous | 84.647 / 84.700% | 44.963 / 44.467% | 87.172 / 87.168% |
| Direct color with completion | 85.023 / 85.076% | 45.952 / 45.455% | 87.192 / 87.188% |
| Brightness adjustment, visible wire only | 85.766 / 85.820% | 46.142 / 45.645% | 87.234 / 87.230% |
| Brightness adjustment with completion | 86.036 / 86.089% | 46.539 / 46.043% | 87.249 / 87.245% |

Direct color matching with completion already cleared the target. Brightness adjustment added 1.013 points to that result in both runs. Adding the expected path and terminal to the brightness-adjusted visible wire added 0.270 / 0.269 points. All three variants recovered one missed damage photo. The final model still missed 39 of 85 damaged connectors.

At seed 42, photo 025 went from zero overlap to 1,862 correct pixels out of 2,183 predicted. On photo 030 the predicted area shrank from 6,953 to 2,853 pixels while the correct area rose from 1,507 to 2,267. The other 310 predictions stayed unchanged in a direct comparison. These two examples motivated the study. An independent evaluation is still needed.

## Reproduction

The [report](normal_parts/shared_overrun_report.py) checks eligibility on all five collections. It refits the earlier connector pipeline, checks the previous aggregate scores and counts against the [housing study](SHARED_RUPTURE.md), and evaluates all 312 connector photos. The other four products reuse archived scores after declining the paired check. Column four of active rows gives the cutoff in pixels.

```sh
for seed in 42 7; do
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B -m normal_parts.shared_overrun_report verify "$seed" \
    ~/Downloads/juice_bottle .artifacts/cross/breakfast_box .artifacts/cross/screw_bag \
    .artifacts/five/pushpins .artifacts/five/splicing_connectors
done
```

[Seed 42 report](shared_overrun_42.txt) · [Seed 7 report](shared_overrun_7.txt)
