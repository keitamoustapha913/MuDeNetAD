# Can the same network learn where things belong on a different product?

The [five-product inspector](FIVE_PRODUCT_PROGRESS.md) uses several engineered ways to find components. This separate experiment removes the product-specific inspection branches and asks a narrower question. Can a network trained on four products learn a useful visual vocabulary for the fifth without updating its weights?

## The learning exercise

Split every photograph into a 32 by 32 grid. Each square gets nine measurements, its average color, how much the color varies and how its color differs from nearby squares. A small network converts these measurements into probabilities over 24 possible visual groups. It receives no coordinates or product names. A group may describe a background or texture. There is no guarantee that it corresponds to an object.

Each training step draws eight different healthy photos from one source collection. At 256 randomly selected positions, average the first four photos' group probabilities. Ask how well the other four fit these same positions. Matching a group that is common everywhere provides little evidence about location. We therefore divide each group's local frequency by its average frequency across sampled positions. Training maximizes the mean log of this match score.

Repeat for 600 steps, cycling through four collections. Freeze the network. For the fifth product, average its outputs on the first 96 healthy training photos at every grid position. Add one image's worth of the overall group distribution to soften the estimate. The same 96-photo budget applies to each source. Healthy validation photos calibrate the alarms.

We rotate the omitted product and run two seeds. This gives ten fitted encoders for the main comparison. Each excludes its target product from gradient updates. The target still supplies healthy reference photos. These products and their benchmark failures were familiar during development, so this is not a blind test.

## Why the alarm matters

A common background can fit many positions equally well. A low position match alone therefore need not mean damage. We compare this rule with KL divergence, which measures how far a patch's group probabilities depart from the usual distribution at its actual position.

Requiring every marked square to exceed the most unusual healthy validation square leaves very little of the defect visible. We tested two changes.

1. Simulate misplaced patches by permuting the grid of each healthy validation photo. Choose among 101 cutoffs by maximizing simulated Dice with an assumed fraction of one misplaced square in twenty. This fraction is a design choice. Some moves exchange similar patches.
2. Sum the amount by which all scores exceed this cutoff. If the total exceeds the largest healthy validation total, highlight the squares above the cutoff. This lets several smaller departures trigger a warning.

The strict method uses the validation maximum for each square. The peak method uses that same maximum to trigger the image warning and the simulated cutoff to paint it. The mass method uses both changes.

## Measurements

The location check compares each healthy validation patch with its own position and a randomly permuted position, counting ties as half. The ranking check measures the chance that a defective pixel outranks a normal pixel within the same defective photo, then averages over photos. Fourteen logical connector masks cover the entire image and have no normal pixel for this comparison. They remain in Dice. We project the grid by nearest neighbor to the working resolution and count actual pixels for each cell, including partial overlaps. All 1,568 test photos contribute to combined Dice, including healthy false positives.

The cluster control fits 24 color and texture groups with k-means on the same four source products. The shuffled control breaks location correspondence during neural training. Both retain the correct target reference positions. The ratio control scores the negative log position match. These controls use the same mass rule.

## Results

Pairs show seeds 42 and 7. Summary percentages give each of the five products equal weight. Alarm and hit counts are totals across products. A hit means at least one defective pixel was marked.

| Method | Healthy position match | Logical ranking | Structural ranking | Mean of combined Dice | Healthy alarms / 575 | Hits / 993 |
|---|---:|---:|---:|---:|---:|---:|
| Cluster | 77.30 / 76.03 | 74.35 / 75.07 | 78.28 / 79.78 | 8.66 / 11.44 | 18 / 8 | 124 / 120 |
| Shuffled | 71.63 / 71.05 | 75.34 / 74.56 | 75.82 / 75.27 | 7.01 / 15.64 | 26 / 10 | 124 / 90 |
| Ratio | 78.43 / 78.19 | 63.60 / 60.98 | 57.55 / 55.59 | 12.41 / 8.17 | 7 / 5 | 146 / 129 |
| Strict | 78.43 / 78.19 | 76.19 / 75.18 | 77.06 / 77.67 | 0.76 / 0.99 | 18 / 22 | 96 / 97 |
| Peak | 78.43 / 78.19 | 76.19 / 75.18 | 77.06 / 77.67 | 11.36 / 6.66 | 18 / 22 | 115 / 117 |
| Mass | 78.43 / 78.19 | 76.19 / 75.18 | 77.06 / 77.67 | 15.72 / 8.85 | 9 / 2 | 145 / 120 |

| Omitted product | Healthy position match | Logical Dice | Structural Dice | Combined Dice |
|---|---:|---:|---:|---:|
| Juice bottle | 80.38 / 80.60 | 22.12 / 27.31 | 2.17 / 2.18 | 19.76 / 24.48 |
| Breakfast box | 82.95 / 81.84 | 50.23 / 5.59 | 5.94 / 2.74 | 41.94 / 4.92 |
| Screw bag | 85.00 / 85.26 | 0.21 / 0.14 | 6.84 / 6.62 | 0.50 / 0.40 |
| Pushpins | 80.76 / 79.56 | 5.68 / 3.85 | 2.22 / 1.66 | 5.12 / 3.62 |
| Splicing connectors | 63.04 / 63.69 | 11.76 / 11.31 | 2.26 / 1.93 | 11.29 / 10.82 |

The second table uses the mass rule. It improved combined Dice over strict thresholding in all ten comparisons. It marked fewer healthy photos overall. It did not consistently outperform the cluster or shuffled controls. The cluster control achieved better average structural ranking in both runs. The large change on breakfast boxes between seeds deserves particular caution.

The strongest position match occurred on bags, yet logical Dice there was below 1%. A model can identify where the bag or background usually appears while failing to notice that an object is missing. A useful next experiment would measure consistency of group quantities across whole images, independent of where individual objects move. A coarse grid also limits the precision of small defect masks.

## Reproduction

The two text files record seed, omitted product, method, validation location accuracy, number of groups with more than 1% average probability, mean logical ranking, pooled logical Dice, mean structural ranking, pooled structural Dice, combined Dice, healthy alarms and defective photos with any overlap. Scores are percentages. Each run compares the entire report at the displayed precision. Replace verify with write to regenerate it. Keep the product order fixed for reproducibility.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for seed in 42 7; do
  python -B -m normal_parts.shared_atlas_report verify "$seed" /data/juice_bottle /data/breakfast_box /data/screw_bag /data/pushpins /data/splicing_connectors
done
python -B -m unittest tests.test_shared_atlas
```
