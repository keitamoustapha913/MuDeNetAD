# Following a bent tip without following a tray divider

The [handle end study](SHARED_DENSE_CAP.md) missed two bent tips in both runs. Across just 16 bent tips the detector marked or missed 3,449 / 3,724 incorrect pixels. Following every connected bright pixel could include a divider touching the tip. A straight outline could miss the displaced metal.

## Learning the outline

Only pushpins passed the recurring-position check across the five collections. We aligned each healthy component, estimated where its thin extension normally begins and ends, and made 6,400 training examples from the first 96 healthy trays per run. These included intact views, shortened tips, gradual bends, sharp bends and tips that turn back toward their original direction. The nearby tray remained visible.

The convolutional network learned to draw two paths together, where the tip moved and where it would normally have been beyond the bend. Intact and shortened examples received empty bend masks. A separate check handles missing metal. The training targets came from simulated changes to healthy crops.

We used the network to refine small existing warnings when at least three quarters of their pixels lay in the extension area. To find a previously missed bend we asked two questions.

1. How much damage does the network predict across the crop? We added its pixel probabilities.
2. How far does the visible centerline of the thin part depart from a fitted straight line? We measured the standard deviation of the vertical errors in thin connected columns.

The product of these scores, capping the second at one pixel, had to exceed its highest value on healthy training and validation crops. We allowed this check on empty predictions and warnings no larger than one fifth of a typical part. It recovered tray 067, where the tip bends back, and 068, where an unrelated small warning had prevented a second look.

On tray 016 a bright divider lined up with the end of a broken tip. A final check on empty predictions measured the longest uninterrupted dark gap along the expected path. The longest gap on healthy examples was 21 pixels in both runs. In the second run, 016 had a 24-pixel gap. The first run already had a warning there.

## What made a difference?

The [replay](shared_dense_curve.txt) shows seeds 42 and 7 on the same 310 photos. A hit means at least one correct pixel. Every variant preserved all 91 logical hits and had zero alarms on 138 healthy trays.

| Method | Physical hits out of 81 | Mean structural Dice per damaged photo | Pooled structural Dice |
|---|---:|---:|---:|
| Previous predictions | 79 / 78 | 76.002 / 74.620% | 80.849 / 80.233% |
| Neural outline, network score alone for new warnings | 79 / 78 | 78.671 / 77.842% | 82.764 / 82.672% |
| Neural outline, centerline score alone for new warnings | 79 / 78 | 78.671 / 77.842% | 82.764 / 82.672% |
| Joint score with previous brightness tracing | 81 / 80 | 77.299 / 76.305% | 81.048 / 80.520% |
| Joint score with neural outline at 0.50 | 81 / 80 | 79.851 / 79.075% | 82.784 / 82.806% |
| Joint score with neural outline at 0.70 | 81 / 80 | 80.279 / 79.212% | 83.142 / 82.992% |
| Add gap check (saved) | **81 / 81** | **80.279 / 80.119%** | **83.142 / 83.098%** |

The joint score found both bent tips that either score alone missed. With the same reviewed photos, the neural outlines at 0.70 outperformed brightness tracing by 2.094 / 2.472 percentage points of pooled structural Dice.

## Independent count and limits

Reloading the masks confirmed 26,104 / 25,996 correct pixels among 29,927 / 29,700 predicted and 32,867 annotated damage pixels. All healthy and logical predictions stayed identical. Pooled logical Dice was 92.322 / 91.800% and combined Dice reached 92.177 / 91.663%. Mean combined Dice per defective photo was 83.323 / 82.692%.

In the first run 15 outlines improved and tray 072 declined from 75.3% to 73.5%. In the second run 16 improved and tray 076 fell from 87.3% to 84.1%. Although every defective photo now has some overlap, tray 067 scored only 49.0% in the second run. Neither run reaches 85% structural Dice.

Test failures guided the simulation and the choice of thresholds. Crop geometry, brightness checks and the rules for reviewing warnings remain hand-designed. These results apply to the standalone detector on this benchmark. The main five-product inspector is unchanged.

## Replay from the repository root

Use the project vision environment and the previous handle end archives. The output directory must exist.

```bash
out=$(mktemp -d)
roots=(~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .artifacts/vision/bin/python -B -m normal_parts.shared_dense_curve_report "$out" "${roots[@]}" > "$out/replay.txt"
diff -u shared_dense_curve.txt "$out/replay.txt"
for seed in 42 7; do
    f=shared_dense_curve_pushpins_${seed}.txt.xz
    cmp "$f" "$out/$f"
done
.artifacts/vision/bin/python -B -m unittest tests.test_shared_dense_curve
```
