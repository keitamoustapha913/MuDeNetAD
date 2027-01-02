# Recognizing a screw that ends too soon

Imagine following a screw with a magnifying glass. The threads continue for a while, then stop at the tip. If we learn what that transition looks like on intact screws, we can look for the same transition earlier on a shorter screw.

## Why this check

The [previous inspector](SHARED_REPEAT_POSE.md) missed 3 and 7 logical defects out of 137 bags. Every one of those predictions was empty. Across the two runs six distinct missed photos showed short screws. On 090 in the second run, the head detector proposed only one screw. On 101 both runs had a candidate for the short screw, but the earlier occupancy check accepted only the longer one. We needed both better candidate coverage and a local way to recognize the tip.

## How it learns

The [tip network](normal_parts/shared_tip_window.py) uses the existing template and the two usual lengths discovered on healthy parts. It reviews weaker head proposals by lowering the four-view search cutoff from 0.24 to 0.05. Earlier checks keep their original cutoff. The tip check runs only on empty predictions.

1. Find clear brightness drops near the usual shorter endpoint in 96 healthy training photos. Use small windows around these drops as examples of tips. Use earlier windows along the same kinds of parts as examples of interiors.
2. Train a small neural classifier on brightness across five strips, the strength of the repeating thread pattern and its strength relative to other texture. The classifier sees local measurements without an absolute position.
3. Search earlier along each candidate with a good template match and visible threads. Require a score above every healthy training and validation candidate and above log(99). The second cutoff was chosen during development. It does not establish a 99% probability of correctness.
4. Follow the center of the threads to correct the angle. If another accepted track has threads extending into the longer length range, draw the missing section up to the usual short endpoint. Otherwise allow the longer endpoint.

The training and validation sets contain 96 and 60 healthy bags here. Test annotations were used to evaluate and investigate failures. The search ranges, texture frequencies, thresholds and two-length assumption are hand-designed. The normalized short endpoint must fall between 98 and 104 to fit these windows. An unseen kind of part may need a different representation.

## Results

Each pair shows seeds 42 and 7. A hit means at least one predicted pixel overlapped the annotation. All rows had one false alarm among 122 healthy bags in each run.

| Check | Logical hits out of 137 | Mean logical Dice | Pooled logical Dice | Pooled structural Dice |
|---|---:|---:|---:|---:|
| Previous | 134 / 130 | 83.068 / 81.019% | 93.020 / 92.059% | 85.139 / 85.218% |
| Brightness inputs to the classifier | 135 / 132 | 83.663 / 81.926% | 93.024 / 92.085% | 85.139 / 85.218% |
| Healthy maximum alone | 136 / 133 | 84.134 / 82.393% | 93.026 / 92.088% | 84.825 / 85.218% |
| Before angle and length correction | 136 / 133 | 84.051 / 81.880% | 93.025 / 92.058% | 85.139 / 85.218% |
| **Complete** | **136 / 133** | **84.134 / 82.393%** | **93.026 / 92.088%** | **85.139 / 85.218%** |

The brightness control still uses thread evidence for filtering candidates and drawing outlines. It missed 101 in both runs. Using the healthy maximum alone put two misplaced warnings on damaged bags 014 and 076 in the first run. This pushed structural Dice below 85%.

The final check changed only 094 and 101 in the first run and 090, 101 and 108 in the second. On 108, correcting the angle and length raised overlap from 1,197 to 2,683 of 4,501 annotated pixels. On 090 it found just one of the two missing sections. Combined Dice rose from 92.868 / 91.926% to 92.875 / 91.954%.

Both runs still miss bag 057, which contains an extra compact part. The second also misses 095, 096 and 127. The next inventory question is why nearby compact parts can escape counting.

## Verification and reproduction

Both evaluations used stored predictions from the preceding bag inspector and its fitted part model. We refitted the tip networks from healthy photos and replayed the experiment from separately saved strips. A separate count of the packed predictions against reference masks checked all 341 bags per run. Other collections retained the [previous scores](SHARED_LATTICE.md) after checking eligibility on healthy images. Benchmark feedback informed development. These runs do not establish blind generalization.

To recompute earlier predictions as well, run from the repository root with the five datasets extracted.

```bash
set -eo pipefail
for seed in 42 7; do
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .artifacts/vision/bin/python -B \
    -m normal_parts.shared_tip_window_report "$seed" ~/Downloads/juice_bottle \
    .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors} \
    | diff -u "shared_tip_window_${seed}.txt" -
done
```

The [seed 42](shared_tip_window_42.txt) and [seed 7](shared_tip_window_7.txt) reports use the [shared format](SHARED_CONTACT_PATH.md). The rows follow the order of the table.
