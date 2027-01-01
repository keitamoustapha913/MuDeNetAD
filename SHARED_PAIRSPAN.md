# Learning how far apart two parts belong

The [previous detector](SHARED_INTERIORS.md) highlighted small portions of assemblies whose overall length was wrong. In 12 short assemblies and two absent assemblies the benchmark marks the entire photograph. Together these cases account for 2,867,200 of 4,550,955 annotated logical pixels at the working resolution. They explain why the pooled score can improve dramatically without recovering a single missed photograph.

## What the model learns

We resize each healthy image to 160 pixels wide and measure the difference between its strongest and weakest color channels. We use the median Otsu threshold from the first 96 healthy training images and a four-pixel square opening to remove thin links. We require two similarly sized dominant regions in every training image, a clean area gap between second and third components across images and relatively stable separation. Every healthy validation image must also contain two regions above the learned size cutoff. Only connectors qualified.

An initial network learned to reflect a point across the middle of the scene. When both components moved inward together it accepted all 12 short assemblies. We removed distance from the input. Each component now supplies only its direction from the average training center. A small neural network predicts the displacement to its partner in units of median training separation. We train in both directions. Both partners must predict a longer separation than observed by more than twice the largest healthy shortfall. We decline the method if that tolerance reaches half the typical separation.

We also flag complete absence. One remaining part or more than two parts leaves the earlier mask intact. The full-frame warning follows this benchmark's annotation convention. That choice, the pair assumption, color extraction and acceptance criteria are engineered. Low saturation or occlusion could cause false absence alarms.

## Connector results

Each pair gives seeds 42 and 7. The distance control doubles the gap from the healthy median to the minimum to set a lower bound. It includes the same absence check.

| Method | Logical Dice | Combined Dice | Mean logical Dice per defective photo |
|---|---:|---:|---:|
| Previous | 32.289 / 37.424% | 31.396 / 35.747% | 13.592 / 13.965% |
| Absence only | 41.848 / 45.195% | 40.428 / 42.969% | 15.061 / 15.489% |
| Distance control | 75.027 / 68.038% | 72.296 / 64.541% | 20.945 / 19.728% |
| Neural displacement | 75.027 / 68.038% | 72.296 / 64.541% | 20.945 / 19.728% |

The simple control matched the neural model on every reported measure. We have evidence for the value of pair separation, with no demonstrated advantage from the neural predictor. Both runs still overlap just 36 / 38 of 108 logical defects. Structural Dice stayed at 12.710 / 8.756%, with 10 false alarms among 119 healthy images in each run. The next priority is learning whether the link and its two endpoints are compatible. In the first run, logical photographs 071–107 alone account for 896,353 missed pixels.

These are retrospective development results. Test failures informed the design. Only healthy images supplied training and calibration data. The four other products reuse archived scores after the eligibility check declines. For connectors the report refits the previous inspector and checks its pooled metrics and counts against the archive before reporting the comparisons.

Run from the repository root with the five data directories in the original order.

```sh
for seed in 42 7; do
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B -m normal_parts.shared_pairspan_report verify "$seed" \
    ~/Downloads/juice_bottle .artifacts/cross/breakfast_box .artifacts/cross/screw_bag \
    .artifacts/five/pushpins .artifacts/five/splicing_connectors
done
```

[Seed 42 report](shared_pairspan_42.txt) · [Seed 7 report](shared_pairspan_7.txt)
