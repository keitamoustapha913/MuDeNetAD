# Can the fine detail network decide when to warn across products?

The [divider crack experiment](SITE_FINE_CHANGE.md) used the material region model as a gate. Here we remove the gate and all earlier predictions. We fit the same small network separately to each product and give it every test photo. This isolates what the network contributes. The [full inventory results](SITE_INVENTORY_TOTALS.md) continue to use the original gated check.

## Why a normal edge could look like damage

The classifier sees the amount by which a pixel exceeds the strongest detail seen nearby on healthy photos. When a training photo helps set its own maximum, this excess is always zero on its healthy pixels. Synthetic edits can exceed the reference. At inspection time a healthy photo can exceed it too. We tested whether showing the network those exceptions would help.

All experiments use the same normal training split, normalization, synthetic mark generator, network architecture, validation procedure and test photos. Each fit uses the last 60 healthy training photos for classifier examples. All healthy training photos contribute to the mean and standard deviation. The only holdout concerns the neighborhood maximum while constructing classifier examples. We restore all training examples to that maximum before validation.

| Sampling | Which photos set the training maximum? | Which sharp healthy pixels are sampled? |
|---|---|---|
| shared | All | Strength above two |
| held | All except the classifier examples | Strength above two |
| hard | Same as held | Pixels exceeding the maximum, sampled with replacement when available |
| mixed | Same as held | Start with the held draw and replace up to 384 samples with distinct positions exceeding the maximum |

Each method also draws ordinary healthy pixels and synthetic marks. The hard method falls back to the held rule if there are no excesses. The mixed method keeps the held random stream so that later synthetic marks stay identical. The hard method can repeat a rare exception many times, which can suppress real defects too.

## Reproduction

Run from the repository root with the five dataset directories. Replace the illustrative paths with local roots.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for seed in 42 7
do
  for method in shared held hard mixed
  do
    python -m normal_parts.site_fine_transfer --seed "$seed" --sampling "$method" \
      juice_bottle breakfast_box screw_bag pushpins splicing_connectors
  done
done
```

The evaluator reports every nonempty prediction as an alarm. On defective photos it separately counts alarms with at least one correct pixel and averages Dice over every photo in the group. A wrong location scores zero, as does silence. The two seeds reuse the same 1,568 photos. Benchmark feedback informed the experiment.
