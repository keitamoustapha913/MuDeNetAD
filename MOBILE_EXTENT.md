# Which lengths belong together?

Two screws can each look normal while both are short. Counting them gives the expected total. To find the problem we need to learn which lengths usually occur together and where each screw would end if it had the other length.

The earlier [moving motif study](MOTIF_SPACE.md) identified one eligible collection across five products. Its length correction ran only after a large warning. That left many incorrect pairs with no warning at all. The new stage checks the relationship directly on every photo of that collection. It reuses the repository's [moving length model](normal_parts/moving_length.py) and [neural compatibility learner](normal_parts/compatibility.py).

## What the model learned

From 360 good training bags, the landmark learner found two recurring points. We estimate a direction for each part by learning a common appearance across rotations. Once aligned, a neural network predicts how far each part continues. Another network learns to predict the length group of one part given the other. No screw coordinates or target lengths are supplied.

The two training starts learned typical endpoints at 54 and 80, then 55 and 80, in the sampled strips. The relation accepted 351 and 348 training pairs and 57 and 58 of 60 normal validation pairs. Recombining validation length groups independently gave about 50% acceptance. The validation images also set confidence limits, so this is a calibration check.

For an incompatible pair, the detector highlights the interval between possible endpoints. When either screw could be responsible it highlights both possibilities. We check the second strongest landmark and the strongest spare against normal validation limits. A separate direction estimate using local contrast must also indicate a violation. If at least two of three quarter-turn views show a normal pair we keep the earlier prediction. The two-part assumption, alignment procedure and voting rules are engineered. Test errors informed these decisions.

## Results on screw bags

Each pair shows seeds 42 and 7. Mean Dice gives every logical photo equal weight.

| Stage | Pooled logical Dice | Mean logical Dice | Logical misses of 137 | Good alarms |
|---|---:|---:|---:|---:|
| Previous | 85.78% / 85.86% | 35.87% / 33.56% | 67 / 72 | 0 / 0 |
| Use all proposed intervals | 82.88% / 79.39% | 60.08% / 57.47% | 21 / 21 | 0 / 2 |
| Also refine centerlines | 83.06% / 79.58% | 63.33% / 60.81% | 23 / 21 | 0 / 2 |
| Check landmark confidence | 87.56% / 87.63% | 65.66% / 65.82% | 22 / 20 | 0 / 2 |
| Confirm with contrast | 87.56% / 87.63% | 65.66% / 65.82% | 22 / 20 | 0 / 1 |
| Check rotations | 87.56% / 87.65% | 65.66% / 65.82% | 22 / 20 | 0 / 0 |

Without the confidence check the detector sometimes replaced a correct bag-wide shortage warning with a small endpoint prediction. The final method changed 60 and 61 photos. No earlier overlapping prediction became a complete miss. An independent sum counted 6,974,841 annotated logical pixels, 5,780,755 and 5,912,426 correctly covered pixels, and 6,229,391 and 6,516,837 predicted pixels.

Across all five products the mean logical Dice per defective photo rose from 70.76% and 69.88% to 78.04% and 77.76%. Physical damage remains a separate problem. Structural Dice on bags reached only 42.90% and 27.61%. See the [five-product comparison](FIVE_PRODUCT_PROGRESS.md).

## Reproduction

Run `python -m normal_parts.mobile_extent_results` for a replay of archived counts. For a fresh fit of this stage, use the project environment and run the following from the repository root.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
folder=$(mktemp -d)
for seed in 42 7; do
    python -m normal_parts.mobile_extent_check .artifacts/cross/screw_bag "$folder" "$seed"
done
python -m normal_parts.mobile_extent_results "$folder"
```

Independent refits produced byte-identical compressed reports at each seed. Earlier stages use archived counts. The archive stores confidence margins, endpoint estimates, checks and mask counts. Repeating these measurements does not establish that every output pixel is identical or that performance transfers to new products.
