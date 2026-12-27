# Finding unexplained texture among moving parts

The [outline detector](STABLE_OUTLINE.md) missed 32 of 82 physically damaged bags in each run. It could find an opening in the packaging while overlooking an unexpected object inside. Simply covering each expected part with a template left visible edges when the template did not fit exactly. Those edges caused alarms on good bags.

We used 360 normal bags to learn where long parts appear. The existing length model aligns them and supplies approximate outlines as training labels. A small neural network learns to recognize their pixels from appearance. We cover these pixels and the compact parts found by template matching, then look for the largest connected group of unexplained edges. We fill its convex hull only when the previous prediction is empty and the edge count exceeds the maximum on 60 normal validation bags.

Only screw bags passed the existing mobile inventory check. Other products retain their previous predictions. The region and part sizes come from normal images. Edge thresholds, mask expansion and the rule for preserving existing predictions are hand-designed.

| Screw bag check | Structural Dice | Mean Dice per damaged photo | Complete physical misses | Good bag alarms |
|---|---:|---:|---:|---:|
| Previous | 53.01% / 52.87% | 42.95% / 43.11% | 32 / 32 | 0 / 0 |
| Projected outlines alone | 54.84% / 55.00% | 50.02% / 49.22% | 24 / 25 | 3 / 2 |
| Learned pixel masks | 62.26% / 62.51% | 53.36% / 53.77% | 21 / 20 | 0 / 0 |

Pairs show seeds 42 and 7. The projection comparison also uses a different margin, so the difference cannot be attributed entirely to the network. The projected outlines recovered four and three logical misses that the learned masks left unresolved. A familiar-looking extra part may be covered by the network. The selected check preserved logical Dice and remains below the 85% structural target. Test failures informed development, so these are retrospective results.

## Reproduce

From the repository root with the vision environment active, replay the saved counts with `python -m normal_parts.mobile_residue_results`. To refit the new stage and regenerate counts for all 341 bag photos, run the following.

```bash
folder=$(mktemp -d)
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for seed in 42 7; do
    python -m normal_parts.mobile_residue_check .artifacts/cross/screw_bag "$folder" "$seed"
done
python -m normal_parts.mobile_residue_results "$folder"
```

Refitting the upstream mobile detector and retraining the segmentation produced byte-identical candidate count archives to retraining with the cached detector at each seed. The archive stores overlap counts, not pixel maps. The replay chooses using predicted areas alone. The output lists pooled logical, structural and combined Dice, mean structural Dice, physical misses, good alarms, mean logical Dice and logical misses. See the [five-product comparison](FIVE_PRODUCT_PROGRESS.md).
