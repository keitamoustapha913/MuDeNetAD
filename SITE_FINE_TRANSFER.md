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

## Results across five products

The totals use 575 healthy, 432 structurally damaged and 561 logically defective photos per run. Mean Dice gives every photo in the indicated defect group equal weight. These are isolated network results. They cannot be added to the existing detector's counts because many warnings overlap earlier predictions.

| Sampling | Seed | Healthy alarms | Structural alarms | Structural overlaps | Structural mean | Logical alarms | Logical overlaps | Logical mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| shared | 42 | 16 | 35 | 12 | 1.338% | 75 | 50 | 1.123% |
| shared | 7 | 20 | 39 | 11 | 1.322% | 77 | 51 | 1.102% |
| held | 42 | 8 | 23 | 9 | 1.032% | 62 | 49 | 1.157% |
| held | 7 | 5 | 18 | 7 | 0.582% | 50 | 38 | 0.805% |
| hard | 42 | 3 | 10 | 5 | 0.418% | 43 | 39 | 0.922% |
| hard | 7 | 2 | 12 | 7 | 0.672% | 45 | 40 | 0.975% |
| mixed | 42 | 4 | 18 | 9 | 0.922% | 54 | 47 | 1.250% |
| mixed | 7 | 6 | 17 | 7 | 0.674% | 61 | 49 | 1.057% |

Holding classifier examples out of the maximum alone reduced healthy alarms from 16 to 8 and from 20 to 5. Sampling the rare exceptions more aggressively reduced these to 3 and 2, but also cut structural overlaps from the original 12 and 11 to 5 and 7. A second fit of the hard method reproduced the alarm counts, overlap counts and three-decimal mean Dice for all five products and both seeds.

The original method found divider cracks 000 and 003 in both runs. Hard sampling lost both. Mixed sampling recovered 003 at seed 42 only, as did the held control. The original gated detector therefore remains the default. Healthy alarm counts alone would favor methods that suppress useful warnings.

## Product breakdown

Each pair lists seeds 42 and 7. Both mean columns are percentages.

| Product | Sampling | Healthy alarms | Structural alarms | Structural overlaps | Structural mean | Logical alarms | Logical overlaps | Logical mean |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| juice bottle | shared | 7 / 8 | 8 / 9 | 4 / 4 | 1.526 / 1.487 | 52 / 52 | 45 / 45 | 3.991 / 3.670 |
| juice bottle | held | 2 / 1 | 7 / 6 | 4 / 4 | 1.467 / 1.478 | 47 / 40 | 44 / 38 | 4.111 / 3.179 |
| juice bottle | hard | 2 / 1 | 5 / 6 | 3 / 4 | 0.736 / 1.591 | 40 / 42 | 39 / 40 | 3.642 / 3.852 |
| juice bottle | mixed | 2 / 2 | 7 / 6 | 4 / 4 | 1.483 / 1.430 | 47 / 48 | 44 / 45 | 4.427 / 3.675 |
| breakfast box | shared | 0 / 0 | 10 / 9 | 7 / 6 | 4.436 / 4.353 | 12 / 11 | 4 / 4 | 0.756 / 1.023 |
| breakfast box | held | 0 / 0 | 5 / 1 | 4 / 1 | 3.061 / 0.823 | 5 / 0 | 3 / 0 | 0.640 / 0.000 |
| breakfast box | hard | 0 / 0 | 1 / 2 | 1 / 2 | 0.829 / 1.371 | 0 / 0 | 0 / 0 | 0.000 / 0.000 |
| breakfast box | mixed | 0 / 0 | 5 / 2 | 4 / 2 | 2.693 / 1.374 | 3 / 3 | 3 / 3 | 0.876 / 0.851 |
| screw bag | shared | 4 / 7 | 11 / 15 | 1 / 1 | 0.433 / 0.484 | 11 / 14 | 1 / 2 | 0.004 / 0.090 |
| screw bag | held | 3 / 4 | 9 / 10 | 1 / 2 | 0.397 / 0.466 | 10 / 10 | 2 / 0 | 0.089 / 0.000 |
| screw bag | hard | 1 / 1 | 4 / 4 | 1 / 1 | 0.446 / 0.213 | 3 / 3 | 0 / 0 | 0.000 / 0.000 |
| screw bag | mixed | 1 / 4 | 4 / 9 | 1 / 1 | 0.203 / 0.402 | 4 / 10 | 0 / 1 | 0.000 / 0.004 |
| pushpins | shared | 5 / 5 | 6 / 6 | 0 / 0 | 0.000 / 0.000 | 0 / 0 | 0 / 0 | 0.000 / 0.000 |
| pushpins | held | 3 / 0 | 2 / 1 | 0 / 0 | 0.000 / 0.000 | 0 / 0 | 0 / 0 | 0.000 / 0.000 |
| pushpins | hard | 0 / 0 | 0 / 0 | 0 / 0 | 0.000 / 0.000 | 0 / 0 | 0 / 0 | 0.000 / 0.000 |
| pushpins | mixed | 1 / 0 | 2 / 0 | 0 / 0 | 0.000 / 0.000 | 0 / 0 | 0 / 0 | 0.000 / 0.000 |
| splicing connectors | shared | 0 / 0 | 0 / 0 | 0 / 0 | 0.000 / 0.000 | 0 / 0 | 0 / 0 | 0.000 / 0.000 |
| splicing connectors | held | 0 / 0 | 0 / 0 | 0 / 0 | 0.000 / 0.000 | 0 / 0 | 0 / 0 | 0.000 / 0.000 |
| splicing connectors | hard | 0 / 0 | 0 / 0 | 0 / 0 | 0.000 / 0.000 | 0 / 0 | 0 / 0 | 0.000 / 0.000 |
| splicing connectors | mixed | 0 / 0 | 0 / 0 | 0 / 0 | 0.000 / 0.000 | 0 / 0 | 0 / 0 | 0.000 / 0.000 |

The network never raised a connector alarm. On pushpins every structural alarm missed the annotated pixels. Better calibration alone has limited value when the network does not locate the right component. A useful next comparison is to learn detail in the coordinate system of each discovered part and compare against this fixed image reference.
