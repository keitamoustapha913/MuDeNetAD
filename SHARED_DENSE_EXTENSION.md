# Finding damage beyond the colored handle

The [previous standalone detector](SHARED_DENSE_RESIDENT.md) missed 36 of 81 damaged pushpin trays in each run. Sixteen of those trays showed bent tips. The network that located the colored handles excluded the thin metal that extended past them. A missing or bent tip could leave the handle looking entirely normal.

## Learning from healthy objects

The five-product occupancy check selected only the pushpin collection. For each detected part, we rotated the photo around the center of the colored shape so its broader end faced right. The median of the aligned healthy crops showed a faint continuation beyond the bright body. In both runs it occupied columns 45 through 80 in the aligned crop. These limits were estimated from the first 96 healthy training photos.

A neural classifier practiced distinguishing intact parts from simulated bends and cuts. We bent the image by shifting pixels sideways beyond a random point. To simulate a cut we replaced the far end with nearby background. We also varied the angle of intact examples slightly.

A narrow line can appear to disappear when the handle is aligned a little incorrectly. We therefore required evidence of damage at three nearby angles. We used the largest healthy training or validation score as the cutoff and tested an additional minimum score of four. The score is the difference between the strongest damage output and the intact output before conversion to probabilities.

We only reviewed trays with an empty previous prediction. For a cut we highlighted the region beyond a sustained gap. For a bend we combined the expected straight outline with nearby connected bright material. The [report](shared_dense_extension.txt) records each changed photo and the pixel counts.

## Results on the same 310 photos

Each pair gives seeds 42 and 7. A hit means at least one correctly highlighted pixel. Mean Dice gives each damaged tray equal weight. Pooled Dice combines pixels across trays and includes false alarms on healthy trays.

| Check | Physical hits out of 81 | Healthy alarms out of 138 | Mean structural Dice | Pooled structural Dice |
|---|---:|---:|---:|---:|
| Previous detector | 45 / 45 | 0 / 0 | 41.898 / 42.890% | 65.150 / 64.083% |
| One angle | 70 / 70 | 5 / 3 | 61.207 / 61.612% | 67.896 / 66.462% |
| Three angles | 70 / 69 | 0 / 2 | 61.207 / 60.840% | 68.977 / 66.561% |
| Three angles, minimum score, straight outline | 70 / 69 | 0 / 0 | 59.181 / 59.347% | 68.154 / 66.868% |
| Three angles, minimum score, traced outline | **70 / 69** | **0 / 0** | **61.207 / 60.840%** | **68.977 / 67.167%** |

The saved predictions use the last row. Both runs changed 29 photos and recovered 14 of the 16 bent tips. Four and five new warnings missed the annotated pixels entirely. The second single-angle run produced four high-scoring healthy parts on three trays.

An independent recount of the saved masks found 20,130 / 19,987 correct pixels among 25,500 / 26,647 predicted pixels and 32,867 annotated damage pixels. All healthy and logical predictions stayed identical to their prior masks. Logical Dice remained 92.322 / 91.800%. Combined Dice reached 91.978 / 91.429%, a small decline in the second run from 91.431%.

## Remaining errors

A damaged handle can reverse the estimated direction. In those cases the warning may land at the opposite end from the true damage. Tray 068 already had an unrelated warning and was skipped. The overlap on tray 058 was only 32 of 727 annotated pixels in the first run. A hit alone says little about outline quality.

The crop size, orientation convention, synthetic distortions, cutoff floor and tracing rules are manual choices. Reviewing benchmark failures informed development. This experiment provides evidence on the current trays only. The main inspector remains unchanged.

## Replay from the repository root

Use the project vision environment and the previous crowded compartment detector archives. The output directory must exist.

```bash
out=$(mktemp -d)
roots=(~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .artifacts/vision/bin/python -B -m normal_parts.shared_dense_extension_report "$out" "${roots[@]}" > "$out/replay.txt"
diff -u shared_dense_extension.txt "$out/replay.txt"
for seed in 42 7; do
    f=shared_dense_extension_pushpins_${seed}.txt.xz
    cmp "$f" "$out/$f"
done
.artifacts/vision/bin/python -B -m unittest tests.test_shared_dense_extension
```
