# Which end of a broken part is missing?

The [previous standalone check](SHARED_DENSE_EXTENSION.md) followed the long axis of a colored handle to look for a metal tip. When much of a handle was missing, the widest remaining piece could point sideways. Reversing the direction alone would still leave the detector looking along the wrong axis. This mattered for both complete misses and partial outlines. On tray 015 the previous first run found just 28 of 473 annotated pixels.

## Learning from intact parts

Only pushpins passed the recurring-position check across the five collections. We used the first 96 healthy training trays to form a median outline of the recurring component. We removed different amounts from either end of this outline, centered the remaining pieces and rotated them in five-degree steps. This lets a short fragment match a healthy part even when the fragment's own long axis has changed.

We compared each observed shape with intact and shortened examples using normalized overlap. We reviewed the strongest improvement per tray when the count matched the healthy median and the previous warning was no larger than a typical part. The largest improvement on healthy training and validation trays was 0.06938 / 0.07032. Applying that threshold alone flagged three and one healthy test trays. A manually selected minimum of 0.10 removed those alarms. Test observations influenced this choice.

The colored shape alone can leave two plausible answers. To decide between them, a neural network learned to distinguish the view beyond the broad end of an intact part from the view beyond its other end. The network received paired views of healthy parts with no defect labels. A separate brightness check measured how often a bright continuation appeared along the expected direction. The saved experiment averages the two signals to rank plausible poses. It projects the missing part back into the original image, including a faint extension learned from the median image where applicable.

## Comparison

The [report](shared_dense_fragment_pose.txt) shows seeds 42 and 7 on the same 310 photos. A hit means at least one correct pixel. Pooled scores include false alarms on healthy trays.

| Method | Physical hits out of 81 | Healthy alarms out of 138 | Mean structural Dice per damaged photo | Pooled structural Dice |
|---|---:|---:|---:|---:|
| Previous masks | 70 / 69 | 0 / 0 | 61.207 / 60.840% | 68.977 / 67.167% |
| Joint score with healthy cutoff alone | 75 / 73 | 3 / 1 | 68.242 / 66.521% | 72.940 / 71.110% |
| Shape alone | 73 / 71 | 0 / 0 | 66.305 / 64.316% | 70.641 / 68.383% |
| Shape and brightness | 75 / 73 | 0 / 0 | **68.415 / 66.628%** | **73.432 / 71.287%** |
| Shape and neural direction | 75 / 73 | 0 / 0 | 68.191 / 66.521% | 73.163 / 71.197% |
| Joint score, colored body only | 75 / 73 | 0 / 0 | 67.816 / 65.954% | 72.774 / 70.557% |
| Joint score, full outline (saved) | 75 / 73 | 0 / 0 | 68.242 / 66.521% | 73.221 / 71.197% |

Both direction checks helped on trays 015 and 017 where shape alone chose the wrong side. The simpler brightness check scored slightly higher than the neural and joint variants. The saved joint masks preserve the neural experiment for further study. These data do not establish an advantage for the neural direction classifier.

## Independent count and remaining gaps

We reloaded the saved masks and checked all 310 predictions per run. Both runs changed 16 physical masks. Thirteen improved and three worsened in each run. Trays 007 and 018 worsened in both. All logical and healthy masks stayed identical. Pooled logical Dice stayed at 92.322 / 91.800% and combined Dice reached 92.028 / 91.478%.

The two archives contained 28,135 / 28,964 predicted damage pixels, including 22,333 / 22,011 correct pixels among 32,867 annotated pixels. Six and eight damaged trays still had no overlap. Both runs missed 005, 011, 024, 056, 067 and 068. Some small breaks leave most of the handle intact and barely change its shape score.

The crop sizes, direction convention, score combination and review rules are hand-designed. Development used benchmark feedback. Transfer to new products remains unverified. The main five-product inspector is unchanged.

## Replay from the repository root

Use the project vision environment and the previous extension detector archives. The output directory must exist.

```bash
out=$(mktemp -d)
roots=(~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .artifacts/vision/bin/python -B -m normal_parts.shared_dense_fragment_pose_report "$out" "${roots[@]}" > "$out/replay.txt"
diff -u shared_dense_fragment_pose.txt "$out/replay.txt"
for seed in 42 7; do
    f=shared_dense_fragment_pose_pushpins_${seed}.txt.xz
    cmp "$f" "$out/$f"
done
.artifacts/vision/bin/python -B -m unittest tests.test_shared_dense_fragment_pose
```
