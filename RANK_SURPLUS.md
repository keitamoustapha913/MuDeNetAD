# When a learned pair has a third member

The [two-inventory detector](DUAL_INVENTORY.md) learned two typical lengths from freely moving landmarks. Its shortage test could identify a missing part. When a third part appeared, the comparison still examined only two. Nine of the twelve remaining zero-overlap screw-bag cases at seed 42 had a positive third landmark response.

## Training and inference

Each normal photograph contributes two likely parts and one distracting candidate. An existing [patch classifier](normal_parts/axis_inventory.py) learns to tell these apart from rotated grayscale crops. The weakest of the three classifier scores must exceed both zero and the highest such score on normal validation images. A control uses the third landmark response directly with its own validation maximum.

The [new comparison](normal_parts/rank_surplus.py) uses the same learned direction ranker for all three candidates. The endpoint network estimates each length. We assign the nearest learned length and check whether removing one candidate restores the normal pair. When two copies are interchangeable, we highlight both. A silhouette comes from aligned normal views near each typical length. We compare this silhouette with the existing practice of widening it by one 128th of the image's long side. A stricter variant also requires all three lengths to fall within the original tolerance.

Compact inventory corrections and missing-part predictions keep priority. Only products with an accepted mobile pair qualify. This uses the earlier normal-only selection for all five products. Only screw bags qualified. The pair assumption, removal check and silhouette expansion are still engineered. Examining test failures informed development, so this is a retrospective experiment.

## Results

The table gives logical Dice percentages for screw bags at seeds 42 / 7. Mean Dice weights each of 137 defective images equally. Pooled Dice includes predicted pixels on clean images. Misses have no overlap with the actual defect.

| Method | Mean | Pooled | Misses | Clean alarms |
|---|---:|---:|---:|---:|
| Previous shared detector | 76.31 / 76.31 | 95.03 / 94.78 | 12 / 13 | 4 / 4 |
| Raw landmark confidence | 81.71 / 81.73 | 95.41 / 95.14 | 5 / 5 | 5 / 4 |
| Patch classifier with original silhouette | 81.33 / 81.35 | 95.34 / 95.10 | 3 / 3 | 5 / 4 |
| Patch classifier with wider silhouette | 83.01 / 83.03 | 95.49 / 95.28 | 3 / 3 | 5 / 4 |
| Require familiar lengths | 82.80 / 82.82 | 95.55 / 95.29 | 4 / 4 | 4 / 4 |
| Require familiar lengths and retry alignment | **83.46 / 83.48** | **95.61 / 95.35** | **3 / 3** | 4 / 4 |

The strict length check rejected both a false alarm on good image 040 at seed 42 and a real defect on image 052 at both seeds. When the classifier accepts three candidates with a repeated length class but the strict check fails, we retry with the [existing template alignment](normal_parts/moving_surplus.py). It requires familiar lengths and non-overlapping projected parts. This recovered image 052 with 8,508 / 8,436 correct pixels out of 9,933 and kept the clean image unchanged. This fallback was selected after examining those cases.

The remaining complete misses were images 094, 097 and 110. Across all five products, mean logical Dice rose from 43.14 / 41.99 to 44.89 / 43.74. Misses fell from 216 / 216 to 207 / 206 out of 561 logical cases. Clean alarms remained 10 / 28 out of 575. The four other products retained their predictions. This comparison covers only the experimental logical detector. Structural localization and the full hybrid detector were outside this test.

Fresh landmark fits and cached landmark runs yielded identical proposal pixel counts on all 198 eligible images per seed and identical aggregate reports. Some floating-point confidence values differed. The archive uses the fresh fits.

## Reproduce

For live inference select `DualInventory.learn(train, val, seed, check_surplus=True)`. A rejected mobile fit returns `None` and the caller retains the earlier detector. For evaluation, the following commands refit the landmark, pair and surplus models where the archived normal selection accepted a pair. The earlier compact and shortage decisions are replayed from their saved counts.

```bash
set -eo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
roots=("$HOME/Downloads/juice_bottle" .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
out=$(mktemp -d)
for seed in 42 7; do
    python -m normal_parts.rank_surplus_check "$seed" "${roots[@]}" > "$out/$seed.json"
done
python -m normal_parts.rank_surplus_results "$out" | cmp - normal_parts_rank_surplus_results.json
python -m normal_parts.rank_surplus_results
python -m unittest tests.test_rank_surplus tests.test_dual_inventory
```
