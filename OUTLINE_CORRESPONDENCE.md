# Can an outline matching rule transfer across products?

The [spatial review](SPILL_SPATIAL.md) required two warnings to share at least 75% of the smaller outline. A small patch inside a much larger warning easily passes this check. We trained a network to compare how much of **each** region is shared. It replaces that cutoff in this optional review. The separate context check still uses a manually chosen validation percentile.

## Learning from pairs of normal regions

For each of up to 64 healthy images per collection, [the sampler](outline_correspondence.py) projects color onto a random direction, splits the result with Otsu's method and finds connected regions on both sides. These regions can be fragments or background. No product coordinates or object names are supplied.

For each region, we perturb either that region or its nearest sampled neighbor. We randomly rotate by up to 20 degrees, multiply linear scale by a factor between exp(−0.7) and exp(0.7), and shift by up to half the equivalent disk radius on each axis. We retain overlapping pairs. The original source tells us whether the outlines came from the same region.

Training balances the two classes. One network sees shared pixels divided by the smaller area. The other also sees shared pixels divided by the larger area. Both have 16 hidden units. The inputs are invariant to exchanging the masks and scaling both areas together. They contain no appearance information.

## Transfer across five collections

For each row, [train](outline_transfer.py) only on the other four products and evaluate synthetic pairs from healthy validation images of the held-out product. Balanced accuracy gives equal weight to correct matches and correct rejections. Each entry averages four seeds. The last column doubles the maximum displacement at evaluation without retraining.

| Held out | Fixed 75% | Learned, one fraction | Learned, both fractions | Both, double shift |
|---|---:|---:|---:|---:|
| Juice bottles | 72.78% | 74.67% | 98.77% | 88.70% |
| Breakfast boxes | 69.02% | 72.60% | 88.38% | 79.40% |
| Screw bags | 67.95% | 72.19% | 92.58% | 81.28% |
| Pushpins | 81.64% | 85.77% | 94.36% | 83.60% |
| Splicing connectors | 79.23% | 83.72% | 96.71% | 86.62% |
| Equal-weight average | 74.12% | 77.79% | 94.16% | 83.92% |

Both fractions beat the fixed rule in all 20 product and seed comparisons at each displacement. At double shift the fixed rule averaged 55.63% and the single fraction averaged 58.07%. Stronger displacement can change which pairs overlap, so the two evaluations need not contain identical pairs. The same normal photos may recur across seeds. The [report](outline_transfer_report.py) cross-checks the breakfast validation rates against a separate fit in the replay.

## What changed on real warnings?

The [replay](outline_correspondence_check.py) uses the same nine breakfast proposals per group as the spatial review. The four transfer fits trained without breakfast boxes and the four local fits trained on breakfast boxes gave identical decisions with both fractions. Both groups changed only structural photos 010, 016 and 024. The single fraction also replaced logical warning 068 in group 1 across all seeds, reducing breakfast logical Dice from 92.81% to 92.09%.

The two-fraction model matched the earlier fixed rule on these real examples. Breakfast structural Dice reached 91.22% and 91.25%. Logical Dice stayed at 92.81%. Five-product pooled structural Dice reached 89.74% and 89.76% with all 15 pooled passes. The other four products retained their original masks. Only the matching network was held out from breakfast training. The upstream detector, segmentation models and spatial context still see healthy examples from that product.

The synthetic task measures region correspondence, not anomaly Dice. This experiment provides evidence for transferring a single geometric decision. It does not show semantic component discovery or blind generalization of the full inspector. The pairing process, transformations, two input features and context rule remain engineered.

## Reproduce

Use the vision environment and the previous spatial evidence files. The transfer files store training pair count, validation counts for different and same regions, then correct counts for one fraction, two fractions and the fixed rule. The replay files store the model configuration, validation rates and two groups of changed keys, breakfast metrics, five-product metrics and target counts.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
roots=(~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
for seed in 42 7 13 29
do
    python -B -m outline_transfer "$seed" 0.5 "${roots[@]}" | cmp - "outline_transfer_$seed.txt" || exit 1
    python -B -m outline_correspondence_check "$seed" 0.5 "${roots[@]}" | cmp - "outline_correspondence_$seed.txt" || exit 1
done
python -B -m outline_transfer_report
python -B -m unittest tests.test_outline_correspondence tests.test_spill_spatial
```
