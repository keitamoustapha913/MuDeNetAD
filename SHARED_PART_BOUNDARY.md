# Where does a damaged part end?

The [wire profile study](SHARED_LINK_PROFILE.md) located part of every logical connector defect. Two problems with its physical outlines stood out. On turned housings it often marked only the interior. On raised levers it marked the brightly colored end but missed much of the rest of the lever.

We changed how these existing warnings are drawn. **The new outlines meet the three pooled targets in both standalone connector runs.** They do not recover any previously missed photos. The main five-product inspector is unchanged.

## Learning the outer edges

We reran the healthy pair search across all five collections. Only connectors qualified. The texture network learned from 96 intact examples. We fitted an oriented rectangle around each of its two main regions and measured brightness and color changes across each side. Each measurement averages 48 samples along the central 80% of the edge.

We moved each sampling window through 19 positions, from nine original pixels inside to nine outside. The network learned to undo each shift. We compared it with keeping the rectangle, learning from shuffled shifts and moving each side to the strongest average color gradient. We revised a whole-part warning only when it exactly matched the earlier texture detector's low-color region.

The error below measures how accurately each method recovered the texture detector's edges after artificial shifts on 60 healthy validation photos. Units are half-resolution pixels. The two numbers in each cell correspond to training seeds 42 and 7.

| Method | Mean absolute shift error | Pooled structural Dice on real photos |
|---|---:|---:|
| Previous warnings | — | 82.668 / 80.688% |
| Fitted rectangle | 2.368 / 2.368 | 83.845 / 82.136% |
| Shuffled targets | 2.431 / 2.379 | 83.789 / 82.434% |
| Neural shift prediction | **0.602 / 0.595** | 83.902 / 82.046% |
| Strongest gradient | 1.602 / 1.603 | **84.578 / 83.513%** |

The network accurately reproduced the earlier detector's edge estimates. Those estimates can already fall inside the true boundary. Following the strongest visible edge worked better on real defects, so we kept that method.

## Learning which part of a row moves

We aligned healthy housings so that the ends facing the connection point the same way. We divided the median appearance across each housing into two segments, choosing the break that minimized variation within each segment. Both brightness and color placed it at 9 of 32 samples. The previous color check started halfway across the housing.

Expanding every matching row warning enlarged a false alarm in the second run. We checked whether the color itself had moved. In each row we measured the average position of the eight bins weighted by their color strength. The smallest healthy positions were 3.759 and 3.661 on a scale from 0 to 7. We revised the original row warning only if that same row fell below the healthy minimum. For its height we compared dividing the entire housing equally with using one learned repeat interval, 15 half-resolution pixels.

| Method | Mean structural Dice per damaged photo | Pooled structural Dice |
|---|---:|---:|
| Previous warnings | 49.147 / 48.621% | 82.668 / 80.688% |
| Gradient and all matching row warnings | 51.601 / 51.523% | 85.933 / 84.797% |
| Require a color shift | 51.881 / 51.591% | 86.176 / 85.112% |
| Require a shift and use learned spacing | **52.031 / 51.754%** | **86.288 / 85.234%** |

## What remains difficult?

| Standalone connector metric | Seed 42 | Seed 7 |
|---|---:|---:|
| Pooled logical Dice | 91.390% | 91.402% |
| Pooled structural Dice | 86.288% | 85.234% |
| Pooled combined Dice | 91.108% | 91.082% |
| Logical photos with any overlap | 108/108 | 108/108 |
| Damaged photos with any overlap | 62/85 | 63/85 |
| Healthy alarms | 0/119 | 2/119 |

Small chips, surface damage and wire defects can still escape detection. The algorithm uses learned texture and spacing alongside engineered alignment, edge selection and warning rules. We inspected test failures and compared variations on these photos, so a blind evaluation is still needed. The smaller structural margin is only 0.234 percentage points.

## Verification and reproduction

We replayed the boundary changes separately on frozen wire profile predictions. Exactly 24 damaged photos changed per run. In seed 42, 23 improved and photo 062 dropped from 91.91% to 91.80%. In seed 7 all 24 improved. Healthy and logical masks were identical to the earlier masks. Recounting the saved masks gave 220,023 / 218,199 correct pixels out of 250,211 / 252,235 predicted pixels, including healthy false positives, and 259,765 annotated damage pixels.

The [complete report](shared_part_boundary_results.txt) includes the earlier comparison rows. The new rows use the prefix `boundary_`. The saved predictions use `boundary_pitch`. The replay needs the [channel mask cache](normal_parts/shared_field_channels_cache.py) from the earlier study.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
out=$(mktemp -d)
roots=(~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
.artifacts/vision/bin/python -B -m normal_parts.shared_part_boundary_report --out "$out" "${roots[@]}" > "$out/replay.txt"
diff -u shared_part_boundary_results.txt "$out/replay.txt"
for seed in 42 7; do
    f=shared_boundary_pitch_splicing_connectors_${seed}.txt.xz
    cmp "$f" "$out/$f"
done
.artifacts/vision/bin/python -B -m unittest tests.test_shared_part_boundary
```
