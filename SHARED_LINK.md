# Learning which parts belong at the ends of a link

The [pair separation experiment](SHARED_PAIRSPAN.md) improved outlines on 14 whole-image annotations but still missed most connector mistakes. A normal-length assembly can be wrong in several ways. For example, a wire can join two matching endpoints whose sizes are both wrong for that wire. Comparing the ends with each other cannot catch that error.

## How the inspection works

Only splicing connectors passed the previous healthy pair discovery test. We use the line between the two centers as a local coordinate system. The model receives neither a product name nor the locations of individual terminals.

1. Measure the colored area across the middle 44% of the span and divide it by the length. Measure both endpoint widths perpendicular to that span. Use the first and last percentiles to reduce the influence of stray pixels.
2. Train a neural network with 24 hidden units on the first 96 healthy images. It predicts the average endpoint width and link coverage from the median middle color divided by its brightest channel. Without that normalization, dim examples inflated the first run's width tolerance from about 16 to 35 pixels. The wider tolerance missed incompatible sizes.
3. Set tolerances to twice the largest absolute error across healthy training and validation images, with a floor of 15% of each training mean. Skip unfamiliar colors beyond twice the largest healthy validation distance to training colors.
4. For a width mismatch, mark the link and the bands between expected and observed edges. Excess coverage suggests extra links. If almost no color is visible, check whether background texture continues throughout the gap. A smooth strip can indicate a pale link. Otherwise mark the space between endpoints.
5. Compare the link's positions near opposite ends. A difference larger than any healthy example triggers a warning between those positions. For compatible assemblies with ordinary coverage, clear earlier warnings larger than twice the squared mean width. Preserve whole-image alarms.

The network learns the color relationship. The measurement windows, texture test, calibration multipliers, mask shapes and suppression rule are engineered. Suppression can remove valid warnings on damaged objects. The study is retrospective because benchmark failures informed these choices.

## What changed on connectors

Both runs use the same test images. Paired numbers show seeds 42 and 7. The shuffled control randomly reassigns the network's training targets while keeping the other checks and recalibrating errors on healthy examples.

| Cumulative check | Logical Dice | Logical overlap out of 108 | Combined Dice |
|---|---:|---:|---:|
| Previous | 75.027 / 68.038% | 36 / 38 | 72.296 / 64.541% |
| Predicted width | 76.487 / 70.073% | 51 / 52 | 73.646 / 66.359% |
| Extra coverage | 77.490 / 71.489% | 61 / 60 | 74.588 / 67.642% |
| Missing link | 81.584 / 75.495% | 72 / 70 | 78.599 / 71.492% |
| Attachment alignment | 83.506 / 77.401% | 91 / 89 | 80.392 / 73.251% |
| Complete with shuffled targets | 82.761 / 81.395% | 74 / 71 | 79.706 / 77.500% |
| Complete | 84.477 / 83.210% | 91 / 89 | 81.281 / 79.165% |

The correct training pairs add 17 / 18 logical overlaps over the shuffled control. Mean logical Dice per defective photo reached 54.200 / 51.931%, up from 20.945 / 19.728%. Overlap can mean just one pixel. Structural Dice remains low at 16.695 / 21.104%. Suppression reduced healthy alarms from 10 / 10 to 7 / 0. In seed 7 it also erased the only overlap on three damaged photos, reducing structural hits from 29 to 26 of 85. The first run retained 23 of 85.

## Reproduction

The report refits the previous detector on eligible products, checks the prior scores and counts, and reuses the archived rows for the four ineligible products. Run from the repository root in the project Python environment.

```sh
for seed in 42 7; do
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B -m normal_parts.shared_link_report verify "$seed" \
    ~/Downloads/juice_bottle .artifacts/cross/breakfast_box .artifacts/cross/screw_bag \
    .artifacts/five/pushpins .artifacts/five/splicing_connectors
done
```

[Seed 42 report](shared_link_42.txt) · [Seed 7 report](shared_link_7.txt)
