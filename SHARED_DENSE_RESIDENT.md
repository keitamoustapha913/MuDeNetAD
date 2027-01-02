# Which object belongs in a crowded compartment?

The [standalone color detector](SHARED_DENSE_REPAINT.md) sometimes outlined a healthy pin together with a small foreign object. In the first run, photos 045–064 with foreign material accounted for 12,490 of 23,494 incorrectly marked or missed pixels. Improving these outlines offered a large potential gain. Simply erasing a familiar pin would also erase evidence when a compartment contained two pins.

## Learning a familiar shape

Only pushpins passed the recurring-position check across the five collections. We aligned outlines from the first 96 healthy training photos and took their median. We looked for this typical shape at different angles inside warnings roughly the size of two objects. When a match covered at least 80% of the template, we examined the largest remaining piece.

A small network practiced distinguishing healthy outlines from copies with the indentations filled in. With the original sizes it rejected every proposed change. After resizing each aligned crop to 33 × 33 pixels, it accepted eight foreign objects and preserved the 12 two-pin warnings in each run. A simpler rule made the same decisions. It checked whether the object filled more of its convex hull than any healthy training or validation example. These results give no evidence that the neural classifier is superior.

## What changed?

The [report](shared_dense_resident.txt) shows seeds 42 and 7 on the same photos. All values below are percentages.

| Method | Pooled structural Dice | Mean logical Dice per photo |
|---|---:|---:|
| Previous masks or original-size classifier | 57.784 / 56.900 | 86.032 / 84.981 |
| Always remove the familiar shape on eligible warnings | 63.548 / 62.400 | 82.158 / 81.119 |
| Resized classifier or simple shape rule | 63.548 / 62.400 | 86.032 / 84.981 |
| Resized classifier and fill indentations | 64.330 / 63.265 | 86.032 / 84.981 |
| Resized classifier and expand by one pixel in four directions | **65.150 / 64.083** | **86.032 / 84.981** |

The saved masks use the last row. All eight changed photos improved in both runs. Every logical and healthy mask stayed identical. Both runs still found part of 91 of 91 logical defects and 45 of 81 physical defects, with zero alarms on 138 healthy trays. Mean structural Dice rose to 41.898 / 42.890%. Pooled logical Dice was 92.322 / 91.800% and combined Dice was 91.968 / 91.431%.

An independent recount of the saved masks found 16,796 / 16,826 correct pixels among 18,694 / 19,646 predicted pixels and 32,867 annotated physical defect pixels. Dice is twice the correct count divided by the sum of the predicted and annotated counts.

This review only edits existing warnings. It cannot recover the 36 missed photos, including bent tips. The size checks and expansion are hand-designed. Test errors informed the choice of experiment and final outline, so a blind evaluation is still needed. The main five-product inspector is unchanged.

## Replay from the repository root

Use the project vision environment and the previous color detector archives. The output directory must exist.

```bash
out=$(mktemp -d)
roots=(~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .artifacts/vision/bin/python -B -m normal_parts.shared_dense_resident_report "$out" "${roots[@]}" > "$out/replay.txt"
diff -u shared_dense_resident.txt "$out/replay.txt"
for seed in 42 7; do
    f=shared_dense_resident_pushpins_${seed}.txt.xz
    cmp "$f" "$out/$f"
done
.artifacts/vision/bin/python -B -m unittest tests.test_shared_dense_resident
```
