# Finding unusual material beyond the inventory

The [erasure network](MOVING_ERASURE.md) can only explain damage on a detected part. Several large misses on bags have a visibly different color or texture. We evaluated a second network on the entire image, using the same procedure independently on all five collections.

## Learning without supplied regions

We reduce the working image to quarter resolution and measure brightness, two color differences, contrast and fine texture in two neighborhoods. We train a network to distinguish measurements from healthy photos from versions with randomly perturbed channels. Corresponding channels receive the same shift at both scales. The score is a classification logit. It does not estimate an absolute probability of damage.

We compare centering and scaling each feature across the product collection with doing this separately at every position. The local variant can flag ordinary material in an unexpected place. It can also hide unusual observations in areas where components move frequently. The network has no product identifier or supplied component positions. The features, training perturbations and grouping rule remain hand-designed.

A smoothed score must exceed the highest score on healthy validation photographs. We extend each warning to neighboring pixels above the 99.5th percentile of validation scores. The matching test annotations are used only for scoring.

## Independent five-product evaluation

Pairs give structural Dice in percent at seeds 42 and 7. These are standalone maps on 1,568 development photos. They do not replace the [hybrid benchmark](FIVE_PRODUCT_PROGRESS.md).

| Product | Collection scaling | Local scaling |
|---|---:|---:|
| Juice bottles | 43.70 / 48.29 | 25.69 / 24.99 |
| Breakfast boxes | 0.04 / 0.03 | 0.92 / 1.26 |
| Screw bags | 39.84 / 36.96 | 26.32 / 20.43 |
| Pushpins | 3.87 / 4.48 | 2.56 / 4.61 |
| Splicing connectors | 27.27 / 16.67 | 7.11 / 6.13 |
| Pooled | 15.93 / 16.13 | 8.87 / 8.59 |

Local scaling reduced healthy alarms from 38 to 10 and 34 to 7, while decreasing physical overlap on several products. Pushpins accounted for 28 and 25 healthy alarms under collection scaling. Local scaling improved juice bottle logical Dice from 2.56 / 2.53% to 24.71 / 24.45%. Neither variant is an adequate standalone logical detector.

## Adding warnings to empty bag predictions

We kept every nonempty warning from the confirmed erasure comparison. The following replay uses saved counts for these cases. No overlap between two predictions needs to be estimated.

| Screw bags | Pooled structural Dice | Mean structural Dice per damaged photo | Physical photos touched | Healthy alarms |
|---|---:|---:|---:|---:|
| Previous | 5.13 / 5.55% | 8.12 / 8.48% | 12 / 11 | 0 / 0 |
| Collection scaling | 41.50 / 38.90% | 24.43 / 22.19% | 34 / 30 | 2 / 3 |
| Local scaling | 29.34 / 23.14% | 17.41 / 18.39% | 23 / 24 | 0 / 0 |

Collection scaling reached 83.10 / 83.07% combined Dice. The additional healthy alarms also reduced logical Dice to 83.86 / 83.85%. Local scaling retained 83.90% logical Dice with combined Dice of 83.08 / 83.00%. Neither approach reaches 85% structural Dice. Benchmark feedback informed this retrospective study.

## Reproduce

Use the five directories in [the setup guide](LIVE_INVENTORY.md). The audit checks annotation areas and prints model seed and local flag, product, logical and structural overlap counts, healthy alarms, pooled logical Dice, pooled and mean structural Dice and pooled combined Dice. The supplement rows refer to screw bags only.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
roots=(~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
python -B -m context_density_check "${roots[@]}" | cmp - context_density_results.txt
python -B -m context_density_audit
python -B -m unittest tests.test_context_density
```
