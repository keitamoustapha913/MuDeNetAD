# When does a color warning cover the whole object?

The [bend study](SHARED_DENSE_CURVE.md) found part of every pushpin defect but left structural Dice near 83%. Eight trays contained a pin with an unfamiliar handle color. The color warning covered much of the handle while the annotation covered the entire pin, including the metal tip. For example, on tray 062 the first run highlighted 610 pixels, 603 of them correct, out of 928 annotated pixels.

## Completing an outline

We aligned the components discovered in 96 healthy training photos and reused the [direction classifier](SHARED_DENSE_FRAGMENT_POSE.md). It learned to tell the view beyond the broad end from the view beyond the other end. The median aligned image supplied the typical outline of the handle and the faint extension connected to it.

We reviewed warnings between 0.75 and 1.75 times the typical area of a handle. We matched the handle alone at three-degree intervals and kept matches with overlap above 0.70. This produced 17 candidates per run. Several short foreign objects resembled handles. Extending every qualifying shape lowered structural Dice.

To check for the thin continuation, we used the first percentile of the classifier scores on 1,035 forward-facing views from 69 healthy validation trays. We also tested a simple brightness check using the same calibration procedure. On the reverse views the network accepted 0 / 1 of 1,035 and the brightness check accepted 20 in each run. Both checks selected the same eight test objects.

The final step corrected the tip direction. Small angle errors near the handle produce larger errors at the far end. We measured the center of the bright material across the expected path and fitted a straight line. The final mask preserves the original warning and adds the projected handle and adjusted tip.

## Results

The [report](shared_dense_whole.txt) gives seeds 42 and 7 on the same 310 photos. Each row keeps the earlier stages frozen.

| Method | Mean structural Dice per damaged photo | Pooled structural Dice |
|---|---:|---:|
| Previous warnings | 80.279 / 80.119% | 83.142 / 83.098% |
| Complete every shape match | 79.759 / 79.663% | 82.410 / 82.490% |
| Brightness check and adjusted tip | 81.162 / 81.090% | 85.217 / 85.353% |
| Neural check and fixed tip | 81.078 / 80.998% | 85.014 / 85.136% |
| Neural check and adjusted tip (saved) | **81.162 / 81.090%** | **85.217 / 85.353%** |

The tip check explains most of the gain. The adjusted direction added 0.203 / 0.217 percentage points. The simpler brightness check tied the network on these test images.

| Standalone pushpin metric | Seed 42 | Seed 7 |
|---|---:|---:|
| Pooled logical Dice | 92.322% | 91.800% |
| Pooled structural Dice | 85.217% | 85.353% |
| Pooled combined Dice | 92.206% | 91.695% |
| Mean logical Dice per defective photo | 86.032% | 84.981% |
| Mean structural Dice per defective photo | 81.162% | 81.090% |
| Mean combined Dice per defective photo | 83.739% | 83.149% |

Both runs met all three pooled targets. Both located at least one correct pixel on 91 of 91 logical defects and 81 of 81 damaged trays, with zero alarms on 138 healthy trays. Mean structural Dice per damaged photo remains below 85%.

## Verification and limitations

We reloaded all 310 saved masks per run. Only trays 045, 051, 052, 054, 060, 061, 062 and 063 changed. All eight improved in both runs. The archives contained 27,525 / 27,513 correctly identified damage pixels out of 31,733 / 31,602 predicted pixels and 32,867 annotated pixels. All healthy and logical predictions stayed identical.

We retrained the direction network with starts 0 through 9 for each frozen input. All 20 trials selected eight objects and reproduced their respective pooled scores. This checks sensitivity to the final classifier's initialization. The photos and earlier detector stages stayed fixed.

Only pushpins qualified for the recurring-position check across the five collections. The shape criteria, crop sizes, score thresholds and line fitting are hand-designed. Test errors informed development. The margin over 85% is small, and a blind evaluation is still needed. The main five-product inspector is unchanged.

## Replay from the repository root

Use the project vision environment and the previous bend archives. The output directory must exist.

```bash
out=$(mktemp -d)
roots=(~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .artifacts/vision/bin/python -B -m normal_parts.shared_dense_whole_report "$out" "${roots[@]}" > "$out/replay.txt"
diff -u shared_dense_whole.txt "$out/replay.txt"
for seed in 42 7; do
    f=shared_dense_whole_pushpins_${seed}.txt.xz
    cmp "$f" "$out/$f"
done
.artifacts/vision/bin/python -B -m unittest tests.test_shared_dense_whole
```
