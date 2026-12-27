# Is a weak response evidence of a missing part?

The [object inventory experiment](OBJECT_QUANTITY.md) discovered four moving parts on normal screw bags. The fourth response fell below the normal validation minimum in 19 test photographs. Twelve had logical defects. Seven had physical damage including broken edges, discoloration and blocked openings. The resulting 113,678-pixel warning was far larger than the 437 to 1,397 marked pixels in each damaged example.

## What changes

We use the existing center network from the mobile inventory experiments to check whether a part is still present. The patch search supplies provisional centers from normal training images. The network practices predicting these centers under changes in brightness, flips and shifts. We compare two training conditions at seeds 42 and 7. One also hides random rectangles in the training crops. Both receive intact center targets.

Let K be the automatically discovered count. On each normal validation image we rank the predicted centers. The largest response at rank K+1 estimates how strong a spurious center can be. The lowest response at rank K estimates how weak a true center can be. We compare the two limits and their midpoint as possible thresholds for overturning a shortage.

When the network supports a full inventory, we select the candidate farthest from the first K−1 template detections. We project the bright material in the median normal crop at that location. The second outline keeps only pixels below their own fifth percentile of normal brightness. A third control returns to the standalone inspector preceding the inventory stage.

## Evaluation scope

The search identified a moving population only on screw bags. Only the 19 shortage cases can change. We refit the search, compare its shortage cutoff to the saved value, verify that each candidate still triggers the shortage rule and check the target pixel totals before scoring. We use the archived predictions for the other images. The replay checks coverage and counts for both training starts. The controls include the same confident type substitutions as before. This experiment evaluates a change in the standalone model, separate from the hybrid benchmark.

## Results

The strongest spare center on normal validation images provided a cutoff that preserved all 12 logical shortage warnings and narrowed all seven broad damage warnings. These results use the median material outline without hidden rectangles.

| Seed | Bag structural Dice before → after | Five-product structural Dice before → after | Five-product combined Dice before → after | Five-product logical Dice |
|---|---:|---:|---:|---:|
| 42 | 1.93% → 6.98% | 3.83% → 4.23% | 40.36% → 41.01% | 46.01% |
| 7 | 2.06% → 5.67% | 5.06% → 5.63% | 41.60% → 42.31% | 47.00% |

Both runs still missed 69 of 82 damaged bags completely. Hiding rectangles during training yielded bag structural Dice of 6.80% and 5.65% and introduced one extra complete miss at seed 42. An outline of normally bright material can leave out a blockage inside a normally empty opening.

## Reproduction

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
out=$(mktemp -d)
for seed in 42 7
do
  for aug in 0 1
  do
    python -m normal_parts.motif_presence_check "$out" "$seed" "$aug" .artifacts/cross/screw_bag
  done
done
python -m normal_parts.motif_presence_results "$out"
python -m normal_parts.motif_presence_results
python -m unittest tests.test_motif_presence tests.test_object_partition tests.test_object_quantity
```

The report with a directory argument regenerates the archive. The report without arguments reads the committed counts.
