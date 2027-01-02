# Finding a broken ring from its remaining edges

This is a separate screw bag experiment after the [color study](SHARED_DENSE_GRADIENT.md). The five-product inspector is unchanged.

The [error audit](shared_dense_overlap_audit.txt) showed that even perfect repairs of complete misses would leave pooled structural Dice below 85%. In photo 017 a rectangle covered much of a damaged part, including its empty center. In 032 the second run marked the wrong part entirely. Both problems suggested checking the center before drawing the outline.

## How it works

The first 96 healthy training photos supply a recurring pattern and its usual count. At the strongest match in each image, the median brightness profile reveals a bright band from radius 15 to 23 pixels. Edges cast votes toward a possible center using these two distances. The inner and outer edges vote in opposite directions. A broken part can still collect enough votes from the remaining curve.

The [sector network](normal_parts/shared_dense_sector.py) learns from artificial gaps around these centers. We compare the longest uninterrupted predicted gap with the largest seen in training and 60 healthy validation images. Each part must have at least as much voting support as the weakest healthy example to be reviewed. We leave blank and oversized warnings alone and skip gaps covering more than two thirds of the directions. Shorter gaps up to half a turn can only trim a broad, overlapping warning. Longer gaps can replace a misplaced warning.

## Results

The [replay](shared_dense_arc_vote.txt) compares the same 341 photos in each run. Scores are percentages.

| Seed | Pooled structural before → after | Mean structural before → after | Physical hits | Pooled logical | Pooled combined |
|---|---:|---:|---:|---:|---:|
| 42 | 83.832 → 84.569 | 76.064 → 76.837 | 79 → 79 of 82 | 95.637 | 95.413 |
| 7 | 83.398 → 84.401 | 75.023 → 76.720 | 78 → 79 of 82 | 95.535 | 95.309 |

Reloading the saved masks gave 122,414 / 123,009 correctly highlighted pixels out of 141,422 / 143,410 predicted and 148,078 actual defective pixels. Every changed photo improved in Dice. All 137 logical and 122 healthy masks stayed identical per run, with zero healthy alarms.

| Changed photo | Seed 42 Dice | Seed 7 Dice |
|---|---:|---:|
| 017 | 33.824 → 51.011 | 33.824 → 51.011 |
| 018 | unchanged | 58.321 → 77.301 |
| 032 | 56.137 → 91.603 | 0 → 91.603 |
| 055 | 80.422 → 91.135 | 80.422 → 91.776 |

The experiment still falls short of 85% structural Dice. Trimming 017 removed correct pixels too. A large apparent gap could displace a valid warning elsewhere. The voting geometry and replacement rules are hand-designed, and benchmark errors guided development. Both runs use the same test photos. Independent validation remains necessary.

## Reproduce

Run from the repository root with the research environment active. Use an empty output directory to avoid overwriting archived masks.

```bash
out=$(mktemp -d)
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m normal_parts.shared_dense_arc_vote \
  .artifacts/cross/screw_bag --save-to "$out" \
  42 shared_dense_gradient_42.txt.xz 7 shared_dense_gradient_7.txt.xz > "$out/report.txt"
diff shared_dense_arc_vote.txt "$out/report.txt"
python -m unittest tests.test_shared_dense_arc_vote
```
