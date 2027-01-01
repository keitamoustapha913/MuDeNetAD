# How much of a compartment changed?

Breakfast boxes accounted for 1,207,519 / 1,327,035 wrong structural pixels after the [mobile damage study](MOVING_DAMAGE.md). The next largest source was connectors at 389,455 / 436,854 pixels. The totals include false alarms on healthy products. On one box, 787 defective pixels triggered a 60,192-pixel warning. We investigated the size of the predicted region.

## Three checks on a material warning

1. **Would a local repair clear the warning?** The [repair test](normal_parts/shared_repair.py) starts with a warning covering exactly one learned region. When a texture peak exceeds its healthy validation limit, we replace that patch and a six-pixel margin with material from the same location in three healthy training photos. We keep the original local texture outline if the median remaining overlap with the whole compartment falls below 10%. A 50% cutoff also narrowed logical case 026 at seed 42, losing nearly half of the correct pixels.
2. **Did both materials change?** For a pair proposed by the earlier neural exchange model, we compare the color and texture averages in each learned interior with the healthy averages. Projecting each change onto the direction toward its partner gives zero at its own healthy mean and one at its partner's mean. The [selected rule](normal_parts/shared_transfer.py) marks both when each moves toward the other by less than two thirds of the distance and more than zero. Otherwise it retains the earlier local warning when the pair would have replaced it.
3. **Which part is empty?** We estimate visible material with the saturation threshold fitted on healthy photos, smoothed over a 23-pixel neighborhood. When less than 60% of a fully flagged compartment has visible material, we outline the missing portion. Below 30% coverage we can also expand a smaller nonempty warning to the missing area. The review leaves empty predictions to the previous inspector.

We also trained an additional neural classifier on simulated one-way and two-way changes. It performed worse than the direct projection rule. The current review still uses neural region discovery, patch classification, exchange proposals and texture scoring. Its final thresholds were selected with benchmark feedback. The two seeds share the same test photos.

## Breakfast-box comparison

Pairs show seeds 42 / 7. Pooled scores include healthy false positives. Mean structural Dice gives each of the 90 damaged boxes equal weight.

| Review | Logical Dice % | Structural Dice % | Combined Dice % | Mean structural Dice % |
|---|---:|---:|---:|---:|
| Previous | 81.29 / 80.15 | 64.14 / 62.57 | 77.19 / 75.71 | 29.36 / 29.32 |
| Local repair | 81.29 / 80.15 | 69.88 / 68.25 | 78.99 / 77.58 | 30.79 / 31.59 |
| Repair and additional classifier | 81.29 / 80.15 | 60.22 / 57.34 | 76.22 / 74.57 | 28.38 / 29.07 |
| Repair and direct projection | 81.29 / 80.15 | 76.27 / 75.34 | 80.60 / 79.48 | 31.95 / 32.99 |
| Also outline missing material | **81.30 / 81.32** | **76.27 / 75.34** | **80.61 / 80.35** | **31.95 / 32.99** |

Both runs still overlap 78 of 83 logical and 48 of 90 structural defects. Healthy alarms remain 3 / 6 out of 102. The improvement is in the boundaries of existing predictions. The second combined score clears the target by only 0.35 percentage points.

Across the five products, pooled logical Dice reaches 85.42 / 85.47%, structural Dice 68.07 / 67.30% and combined Dice 83.76 / 83.66%. The optional review now passes 11 of 15 product targets. Four structural targets remain below 85%. Results for the four unchanged routes reuse the previous counts. The larger hybrid system remains a separate experiment.

## Reproduction

Use the repository vision environment. Only breakfast boxes selected the material route in the five-product evaluation. The archive commands below cover that route. The live check refits the earlier stages and verifies actual area, predicted area and overlap on every photo. The report uses counts for the unchanged routes.

```bash
set -eo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
root=.artifacts/cross/breakfast_box
for seed in 42 7; do
    python -B -m normal_parts.shared_repair_check "$seed" "$root" | gzip -9n | base64 > "shared_repair_$seed.txt"
    python -B -m normal_parts.shared_transfer_check "$root" "$seed" | gzip -9n | base64 > "shared_transfer_$seed.txt"
    python -B -m normal_parts.shared_transfer_live "$root" "$seed"
done
python -B -m normal_parts.shared_transfer_report
python -B -m unittest tests.test_shared_transfer
```

For inference, use TransferReview.learn(train, valid, seed) with the healthy arrays described in the [live inspector example](SHARED_LIVE.md). Its predict method accepts one image. The default Inspector remains unchanged.
