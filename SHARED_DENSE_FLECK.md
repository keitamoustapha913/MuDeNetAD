# Finding a foreign object made of familiar colors

The four largest errors in the first [fragment study](SHARED_DENSE_FRAGMENT_POSE.md) came from trays 050, 059, 058 and 056. Their outlines included 3,784 incorrect or missed pixels, more than all 16 bent tips together (3,449). Two metal pieces with holes were only partly marked. One screw went undetected and the other overlapped the prediction by just 32 pixels.

Some of the same colors occur on healthy trays. Individual bright edges also occur around the dividers. What distinguished these pieces was a connected area of many small changes in color on a dark surface.

## How the check works

1. Measure the difference between red and blue and compare it with a blurred copy. Average the fine changes over nearby dark, colored pixels.
2. Find connected patches above a fixed level and add up how far each pixel exceeds that level. Keep the highest scoring patch. Measure the largest score in the first 96 healthy training photos and all healthy validation photos of each product.
3. Compare the healthy maximum with a stricter cutoff of twice that maximum. On pushpins the healthy maximum was 415.382. The first cutoff flagged a healthy tray and lost one damage hit in each run. The stricter cutoff retained the four metal objects and two colored pins.
4. Refine the rough outline. A brightness check keeps pixels above the most common gray level plus eight and closes small gaps. A neural network learns to trace simulated textured shapes on healthy photos. The saved prediction includes pixels selected by either method.

We trained one network per seed using all five collections together. For each of 480 healthy photos we made three artificial overlays with varied shape, color, blur and texture. The network received local color, texture and an approximate region. It learned to predict the original artificial mask. No real defect annotation was used in training.

## Pushpin results

The [replay](shared_dense_fleck.txt) compares runs 42 and 7 on the same 310 photos. Each row replaces the previous outline only when the check triggers. A hit means at least one correct pixel.

| Variant | Damage hits out of 81 | Healthy alarms out of 138 | Mean structural Dice per damaged photo | Pooled structural Dice |
|---|---:|---:|---:|---:|
| Previous predictions | 75 / 73 | 0 / 0 | 68.242 / 66.521% | 73.221 / 71.197% |
| Rough outline at healthy maximum | 74 / 72 | 1 / 1 | 67.403 / 65.871% | 72.778 / 71.595% |
| Rough outline at twice the maximum | 76 / 74 | 0 / 0 | 70.998 / 69.569% | 77.475 / 76.277% |
| Brightness refinement | 76 / 74 | 0 / 0 | 71.518 / 70.089% | 78.880 / 77.630% |
| Neural refinement | 76 / 74 | 0 / 0 | 71.449 / 69.909% | 78.513 / 76.948% |
| Both refinements (saved) | **76 / 74** | **0 / 0** | **71.598 / 70.167%** | **79.056 / 77.810%** |

Most of the gain came from identifying connected texture. Adding neural refinement to the brightness check contributed 0.176 / 0.180 percentage points. The combined method changed six photos in each run. Five improved in the first run and all six improved in the second. Tray 052 fell from 87.1% to 85.7% in the first run. Tray 056 rose from zero to 85.9% in both.

Reloading the archives confirmed 25,501 / 25,226 correct pixels among 31,647 / 31,973 predicted and 32,867 annotated damage pixels. All healthy and logical predictions stayed identical. Logical Dice was 92.322 / 91.800% and combined Dice reached 92.106 / 91.571%. Five and seven damaged trays still had no overlap. Both runs missed 005, 011, 024, 067 and 068.

## Transfer and limitations

We ran the same texture check on all 1,568 photos. Used alone, it found part of six damaged trays and one damaged screw bag, with no alarms on 575 healthy products. It did not trigger on juice bottles, breakfast boxes or connectors. On screw bag 054, the earlier [bag inspector](SHARED_DENSE_EDGE_RANK.md) already achieved 90.66% Dice, above the roughly 86% from this check. We only updated the standalone pushpin archives.

The trigger, channel selection and cutoff multiplier are manual choices informed by test failures. We still need a blind evaluation. Training the outline network on all five products does not establish that it can learn when to use this check. The main five-product inspector is unchanged.

## Replay from the repository root

Use the project vision environment and the previous fragment orientation archives. The output directory must exist.

```bash
out=$(mktemp -d)
roots=(~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .artifacts/vision/bin/python -B -m normal_parts.shared_dense_fleck_report "$out" "${roots[@]}" > "$out/replay.txt"
diff -u shared_dense_fleck.txt "$out/replay.txt"
for seed in 42 7; do
    f=shared_dense_fleck_pushpins_${seed}.txt.xz
    cmp "$f" "$out/$f"
done
.artifacts/vision/bin/python -B -m unittest tests.test_shared_dense_fleck
```
