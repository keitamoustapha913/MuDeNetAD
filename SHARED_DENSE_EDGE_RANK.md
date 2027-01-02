# How unusual is this edge in a healthy product?

The [earlier torn edge classifier](SHARED_DENSE_FRAY.md) sometimes gave very different scores to ordinary plastic after retraining. On one frozen set of screw bag predictions, only two of ten classifier starts exceeded 85% structural Dice. We tested whether more training images would help and whether a score could be judged relative to healthy examples.

## What changed

We kept the [same input masks](SHARED_DENSE_ARC_VOTE.md), the same foreground estimate and the same network architecture. We sampled 512 interior pixels per healthy validation image, giving 30,720 reference scores across 60 photos. With 96 training images, the score exceeded by just 0.5% of those pixels was 0.688 for classifier seed 42 and 0.920 for seed 7. A single cutoff therefore allowed very different amounts of ordinary material into the prediction.

We compared three ways to extend existing warnings. They all require at least 25% exposed background, exclude the usual outer seam and keep connected regions.

- **Fixed** uses the earlier 0.90 cutoff and skips warnings with more than 60% exposed background.
- **Paired** also reviews those skipped warnings with a stricter 0.98 cutoff. This isolates the effect of reviewing more tears.
- **Rank** uses the same warnings as paired. It derives both cutoffs from healthy validation scores. For a mixed warning, it uses the 99.5th percentile. For a mostly exposed opening, it uses the 99.9th percentile.

The fractions and percentile levels are design choices. No defect masks were used for training or validation calibration. Benchmark errors informed the design.

## Archived results

The [replay](shared_dense_edge_rank.txt) uses all 360 healthy training photos for the new classifier. The rest of the inspector stays frozen. Each row uses the same seed for the earlier predictions and the new classifier.

| Seed | Previous pooled structural | New pooled structural | Mean structural per photo | Pooled logical | Pooled combined |
|---|---:|---:|---:|---:|---:|
| 42 | 85.067% | 85.497% | 77.549 → 77.981% | 95.637% | 95.428% |
| 7 | 85.003% | 85.367% | 77.545 → 77.901% | 95.535% | 95.325% |

Compared with the archived torn edge classifier, 12 / 11 outlines improved and 2 / 3 worsened. The largest decline was 0.89 percentage points on bag 015. The replay's individual change lines compare against the earlier input masks before either edge method. Reloading the final masks confirmed 125,922 / 126,556 correct pixels among 146,485 / 148,420 predicted pixels and 148,078 actual defective pixels. Every logical and healthy prediction stayed identical to the torn edge archives. Both runs still located 79 of 82 damaged bags and 137 of 137 logical defects with no alarms on 122 healthy bags.

## Stability

We repeated classifier training with the original ten starts and ten additional starts numbered 10 through 19. Each trained classifier reviewed both frozen inputs. The table shows how often pooled structural Dice exceeded 85% and the mean score across starts.

| Healthy training photos | Frozen input | Fixed | Paired | Rank |
|---|---:|---:|---:|---:|
| 96 | 42 | 20/20 · 85.129% | 20/20 · 85.426% | 20/20 · 85.486% |
| 96 | 7 | 3/20 · 84.958% | 20/20 · 85.254% | 20/20 · 85.313% |
| 360 | 42 | 20/20 · 85.124% | 20/20 · 85.450% | 20/20 · 85.495% |
| 360 | 7 | 1/20 · 84.953% | 20/20 · 85.278% | 20/20 · 85.322% |

Reviewing mostly exposed openings recovered most of the gain. Calibrating the cutoffs added about 0.045 percentage points on average with 360 training photos. It sometimes scored lower than paired on individual starts. Increasing the training set alone did little. The lowest rank score with 360 photos was 85.265%. Both archived masks were byte-identical across two replays.

These runs reuse the same test photos and sampled training pixels. They test sensitivity to initialization and minibatch order. They do not measure performance on new products. Only screw bags qualified for the earlier mobile inventory route. The main five-product inspector is unchanged.

## Reproduce

Run from the repository root with the research environment active.

```bash
out=$(mktemp -d)
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m normal_parts.shared_dense_edge_rank \
  .artifacts/cross/screw_bag --save-to "$out" \
  42 shared_dense_arc_vote_42.txt.xz 7 shared_dense_arc_vote_7.txt.xz > "$out/replay.txt"
diff shared_dense_edge_rank.txt "$out/replay.txt"
for seed in 42 7
do
  cmp "shared_dense_edge_rank_${seed}.txt.xz" "$out/shared_dense_edge_rank_${seed}.txt.xz"
done
python -m unittest tests.test_shared_dense_edge_rank
```
