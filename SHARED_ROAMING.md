# Learning a count when the parts move

Two healthy bags can contain identical parts at completely different locations. Matching each location to a reference is unreliable here. In the [previous transfer experiment](SHARED_SEAMS.md), logical predictions overlapped only 3 or 4 of 137 defective bags.

## A different training protocol

The earlier networks still train on four source collections. We now allow a small additional network to learn from the first 96 healthy training images of the target itself. Healthy validation photos calibrate the cutoff and contribute to the estimated region where a part may appear. This is target adaptation. Keep these scores separate from frozen transfer and from the older hybrid inspector.

1. Look for contrasting patches that still have structure after averaging four quarter turns. Try four patch sizes on two healthy images.
2. On 20 healthy photos, rank the strongest matches for each patch. Seek a consistent drop between adjacent ranks. Reject matches that usually stay in the same place. With a minimum median correlation drop of 0.1, only bags qualify. The largest drop is after match four. No part names or counts are supplied.
3. Treat the first four patches in each normal bag as probable parts and the next four as distractors. Train a small neural classifier with quarter turns. Scan every position with the learned weights and repeat training three times with the model's own strongest candidates added. This exposes confusing reflections and other background patterns.
4. Trigger when the fourth strongest response falls below every healthy reference. For a missing item, highlight the convex hull of normal part centers expanded by half a patch. This estimates a plausible search area. It cannot say exactly where an absent item would have landed.

The selection threshold, scales, motion test and area rule are engineered. The rank search covers counts two through seven. Synthetic tests recover counts two, three and four for moving square motifs and reject a stationary example. We examined benchmark failures during development, so the results are retrospective.

## What the network contributed

Each pair shows seeds 42 and 7. Controls use the same healthy reference protocol and the same base inspector. The template control ranks by normalized correlation. The initial network stops before adding its own examples.

| Screw bag method | Logical Dice | Logical hits / 137 | Structural Dice | Combined Dice |
|---|---:|---:|---:|---:|
| Previous transfer | 1.137 / 1.087% | 3 / 4 | 9.674 / 10.328% | 2.149 / 1.927% |
| Template | 10.045 / 10.420% | 6 / 7 | 8.110 / 8.200% | 9.784 / 10.177% |
| Initial network | 20.485 / 14.772% | 11 / 9 | 9.674 / 10.328% | 19.352 / 14.401% |
| Retrained network | 28.232 / 28.524% | 15 / 16 | 9.674 / 10.328% | 26.343 / 27.113% |

All four methods flagged one of 122 healthy photos in each run. The retrained network added 12 logical hits per seed without changing structural hits. The mean of the five combined product scores reached 47.79 / 42.74%. The other four products inherited their scores after the new discovery check declined to activate.

The remaining gap is large. A detector that counts one family cannot distinguish a substitution that preserves its total. It also has no way to detect a missing part of another family. A useful next experiment is to test whether the learned patches split into subgroups with consistent counts across healthy sets.

## Reproduction

Run from the repository root. Replace verify with write to generate the reports.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for seed in 42 7; do
  python -B -m normal_parts.shared_roaming_report verify "$seed" /data/juice_bottle /data/breakfast_box /data/screw_bag /data/pushpins /data/splicing_connectors
done
python -B -m unittest tests.test_shared_roaming
```

Rows give seed, product, method, discovered count, logical Dice and hits, structural Dice and hits, combined Dice and healthy alarms. The report checks prior scores against the boundary archive on active folds. Inactive folds reuse archived scores.
