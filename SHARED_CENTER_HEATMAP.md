# Separating touching parts by predicting their centers

The [previous inspector](SHARED_SPOKE_GROUPS.md) found part of every logical defect in the first run. The second run missed two short screws. We traced both misses to the points where length inspection starts.

* On 095, the earlier head detector gave a weak response around the actual head and a stronger response near a neighboring shaft.
* On 096, two touching heads produced one broad area of high scores. Smoothing and keeping only local peaks left one center for two parts.

Even an accurate length check cannot measure a screw it never examines.

## Learning centers from healthy photos

Imagine putting one small dot at the center of each screw head. Two touching heads would still have two separate dots. The [new network](normal_parts/shared_center_heatmap.py) learns to place those dots without anyone drawing them.

1. Reuse the earlier estimates of head position on 96 healthy training bags. Keep good template matches with a clear thread pattern. Discover the most frequent number of reliable matches and require a majority of photos to agree. Both runs found two. This left 69 and 62 training bags.
2. Place a smooth peak at each of those centers. Train a convolutional network on random crops, reflections and quarter turns to predict the peaks from brightness, local variation and fine detail.
3. At inspection time, average predictions from four rotations in the original coordinates. Align a healthy template at each peak and measure the thread pattern along the shaft.
4. Retrain the [tip classifier](SHARED_TIP_WINDOW.md) using the new proposals. Keep the existing confidence rule and calibrate it on the training bags and 60 healthy validation bags.
5. If the previous prediction was empty, use the new outline. If the predictions overlap, keep all pixels from both. If they are disjoint, preserve the earlier warning.

The final rule is a design choice. On damaged bag 020 the new check would have replaced a correct physical warning with an unrelated inventory warning. On logical bag 090 in the first run the same rule prevented adding a useful second outline.

## What changed on the 341 test bags?

Each pair shows seeds 42 and 7. A hit requires at least one correct pixel. All variants flagged one of the 122 healthy bags in each run.

| Experiment | Logical hits out of 137 | Mean logical Dice | Pooled logical Dice | Pooled structural Dice |
|---|---:|---:|---:|---:|
| Previous inspector | 137 / 135 | 84.783 / 83.606% | 93.048 / 92.742% | 85.139 / 85.218% |
| Narrower smoothing on earlier detector | 137 / 136 | 85.553 / 85.111% | 93.073 / 92.777% | 85.139 / 85.218% |
| New centers with earlier tip training | 137 / 135 | 85.768 / 84.512% | 93.075 / 92.768% | 85.048 / 85.218% |
| Fill empty predictions only | 137 / 137 | 84.783 / 84.931% | 93.048 / 92.760% | 85.139 / 85.218% |
| Replace every warning when a new one exists | 137 / 137 | 85.421 / 85.200% | 93.090 / 92.777% | 84.574 / 84.649% |
| **New centers, retrained tips and overlapping outlines combined** | **137 / 137** | **85.635 / 85.969%** | **93.073 / 92.788%** | **85.139 / 85.218%** |

The narrower control used a 3 × 3 smoothing window on the old head map and the same peak search, template matching, retraining and combination as the new model. It recovered 096 but missed 095 in the second run. With the new centers and the earlier tip classifier, a healthy candidate raised the second run's cutoff to 12.60, above both missed screws' scores. Retraining on the new proposals brought the cutoff back to 4.60.

| Recovered bag in seed 7 | Actual pixels | Predicted pixels | Correct pixels | Dice |
|---|---:|---:|---:|---:|
| 095 | 879 | 912 | 826 | 92.24% |
| 096 | 2,209 | 2,104 | 1,928 | 89.40% |

Combined pooled Dice rose to 92.920 / 92.641%. All healthy and physical predictions were unchanged. The final model changed 19 logical outlines in each run. It improved 12 / 11 and worsened 7 / 8. On 105 in the first run, including excess background dropped Dice from 96.83% to 71.44%. The biggest gain in that run was 112, up from 31.23% to 80.63%.

Both runs now overlap all 561 logical defects across the five products. A tiny overlap counts. This result leaves room for substantial outline errors and gives no guarantee on unseen photos. Benchmark feedback informed the design, which still relies on engineered proposal filters, normalized length ranges and combination rules.

## Verification and reproduction

We reused stored predictions from the preceding inspector and its fitted part model. We refitted the center and tip networks on healthy photos. A replay using separately generated candidate strips reproduced the report rows. We compared the saved final masks pixel for pixel and independently counted overlap on all 341 bags in both runs. The other four products retained their archived scores after eligibility checks on healthy images.

To recompute earlier predictions as well, run from the repository root with the five datasets extracted.

```bash
set -eo pipefail
for seed in 42 7; do
  for mode in learned narrow; do
    flags=()
    prefix=shared_center_heatmap_
    if [[ $mode == narrow ]]; then
      flags=(--narrow)
      prefix=shared_center_heatmap_narrow_
    fi
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .artifacts/vision/bin/python -B \
      -m normal_parts.shared_center_heatmap_report "${flags[@]}" "$seed" ~/Downloads/juice_bottle \
      .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors} \
      | diff -u "${prefix}${seed}.txt" -
  done
done
```

See the learned runs [42](shared_center_heatmap_42.txt) and [7](shared_center_heatmap_7.txt) and the narrow controls [42](shared_center_heatmap_narrow_42.txt) and [7](shared_center_heatmap_narrow_7.txt) in the [shared report format](SHARED_CONTACT_PATH.md).
