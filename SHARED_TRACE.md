# Can the body predict where the tip belongs?

After the [insertion experiment](SHARED_INSERT.md), six damaged photos in the first run and five in the second still had no overlap. Some ends were missing, some tips bent, and some predictions extended across compartment walls.

The optional [trace review](normal_parts/shared_trace.py) uses the repeated arrangement discovered in healthy photos. It fits the existing fragment decoder again to identify outlines that cross compartment walls. It clips a prediction only when its area equals the decoder area. Equal areas can coincide by accident. The review also measures the widths of aligned healthy ends. An unusually narrow end can fill an empty prediction.

For thin extensions, we trace paths in healthy images using brightness and color. The network gets the aligned body appearance and predicts a line's offset and slope. We train it to follow the reliable healthy paths using a robust regression loss. On a new photo we compare the observed path to the predicted one. We use the existing path deviation and curvature checks calibrated on healthy training and validation examples. The candidate mask covers both the observed and expected paths. These checks and the alignment procedure are engineered.

## Results on pushpins

Each pair gives seeds 42 and 7. A hit means at least one defective pixel was highlighted.

| Method | Structural Dice | Mean per damaged photo | Hits out of 81 |
|---|---:|---:|---:|
| Insertion review | 81.83 / 82.25% | 72.05 / 73.89% | 75 / 76 |
| Add boundary checks | 83.11 / 83.52% | 75.70 / 77.57% | 78 / 79 |
| Boundaries and linear regression | 84.11 / 84.24% | 79.07 / 80.01% | 81 / 81 |
| Boundaries and neural regression | 84.03 / 84.15% | 78.95 / 79.87% | 81 / 81 |

The simpler regression achieved slightly higher Dice at both seeds. The neural experiment recovered every missed image but still fell short of 85%. Neither predictor triggered alarms on the 138 healthy photos. The 91 logical cases retained their scores. This is a retrospective experiment on a familiar benchmark. Only pushpins qualified for the array route. The other four products use previous counts in the five-product report.

## Reproduce

Run from the repository root with the vision environment active. The first command inside the loop regenerates the control records. The second refits the neural pipeline from healthy photos and checks predicted area, annotated area and intersection on each of 310 photos. Matching these counts does not guarantee identical mask locations.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for seed in 42 7; do
  python -B -m normal_parts.shared_trace_check .artifacts/five/pushpins "$seed" | gzip -9n | base64 > "shared_trace_$seed.txt"
  python -B -m normal_parts.shared_trace_live .artifacts/five/pushpins "$seed"
done
python -B -m normal_parts.shared_trace_report
```
