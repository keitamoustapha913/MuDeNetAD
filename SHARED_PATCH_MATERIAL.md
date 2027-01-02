# Which materials usually appear together in this area?

The [texture study](SHARED_PATCH_GRAIN.md) added only one or two new physical breakfast box detections to the shared color network. A particular spot in a box can look very different from one healthy photo to the next. A larger area may still have a predictable mixture of food. We tested whether learning these mixtures would help the same network inspect five products.

This is a standalone development experiment. The main inspector and its results are unchanged. The network has no product name, supplied component coordinates or real defect labels. All comparisons use the same 1,568 benchmark photos. Benchmark feedback informed development, so this is not a blind evaluation.

## Learning the normal mixture

1. Use the first 192 sorted healthy training photos of each product. At each position measure brightness, two color channels independent of brightness, and how much detail disappears at three levels of smoothing. Measure detail at a long edge of 640 pixels before reducing to 160.
2. Sample 256 patches per photo. Standardize the six features with minimum scales to avoid amplifying nearly constant measurements. Run 20 iterations of k-means with 16 initial examples chosen by a fixed random seed. Assign each patch to the most similar learned example. A group can represent several materials with similar appearance, or just a highlight or edge. Sixteen is a design choice.
3. Learn the normal fraction of each group at every position, both at a single pixel and over squares 5, 13 and 31 pixels wide. Estimate the mean and variance across the healthy reference photos. Add the reciprocal of the number of reference photos to each variance before taking the square root.
4. For a new photo, calculate the largest standardized excess of any group, the largest standardized shortage, and the sum of absolute differences in fractions. Repeating this at the four scales gives twelve measurements. The network sees these measurements after a log transform. Group numbers are local to each collection and never enter the classifier.
5. On the next 96 healthy training photos per product, replace an ellipse of group assignments with a shifted patch from a different healthy photo of the same product. Train one network across all five collections to distinguish the edited area from its surroundings. Some edits can leave the mixture unchanged. We draw 256 positive and 256 negative samples per photo and run 500 optimizer steps with batches of 1,024 samples.

The method learns what looks similar and how much of each appearance is expected nearby. It does not yet infer that one physical object might contain several of these appearances.

## Comparisons

| Report key | Evidence used for each warning |
|---|---|
| shared | The previous [color model](SHARED_PATCH_PALETTE.md) trained with synthetic tints |
| point | The mixture network retrained with all nine neighborhood measurements removed |
| mix | All four scales with the same simulated edits and sampled locations |
| excluded | All four scales with the target excluded from neural weight updates |
| distance | Largest standardized excess in the 13-pixel window alone |
| context | The mix network using the nearest healthy product variant when distinct variants are found |
| plus_* | Union of the named predictions and the color network predictions |

The excluded network still has healthy target examples for the appearance groups, expected fractions and calibration. The color model always sees all five products. Each detector requires a peak exceeding zero and its largest healthy validation score on that product. For neural scores, keep the connected region above zero around the peak. For direct distance, keep the connected region above half the healthy maximum.

The [report](shared_patch_material_results.txt) compares every method with color on identical photos. Any overlap counts as a hit. Unions retain every previous hit by construction, but can include excess healthy pixels. Pooled Dice includes healthy false positives. Mean Dice gives each defective photo equal weight. The same 575 healthy photos appear in all three score groups and count once per comparison.

## What is the right reference for a bottle?

The first variant test grouped healthy images by their overall fractions of the 16 patch types. It accepted no collection. On bottles, the best separation score was 0.722, below the 0.75 threshold used in the [earlier variant experiment](normal_parts/variant_extent.py). The fractions can vary with both the kind of product and the lighting. We tested the two mean chroma channels to separate color from brightness.

For either representation, fit two through six groups. For each photo, compare its average distance within its own group with the smallest average distance to a different group. Average one minus their ratio across photos. Require a score of at least 0.75 and at least 10% of the reference photos in each group. The final procedure tries chroma first, then fractions. With no accepted split, it uses the original reference.

On bottles, chroma separated three groups of 66, 64 and 62 healthy photos with a score of 0.905. The algorithm received no fruit names. At inspection time it chooses the closest group center and uses that group's expected local fractions and variation. It keeps the same neural weights and calibrates the new scores on healthy validation images. The smaller reference size also changes the variance floor. These comparisons cannot isolate the effect of grouping from the effect of that regularization.

### Bottle performance with the same mixture network

Values show training seeds 42 and 7. These rows exclude the color network.

| Reference | Logical hits of 142 | Pooled logical Dice | Physical hits of 94 | Pooled structural Dice |
|---|---:|---:|---:|---:|
| All healthy bottles | 60 / 60 | 36.206 / 36.786% | 7 / 9 | 9.379 / 12.571% |
| Closest healthy variant | 93 / 96 | 56.792 / 56.712% | 25 / 26 | 42.785 / 42.366% |

Neither version flagged any of the 94 healthy test bottles. After combining with color, variant-aware logical Dice reached 57.761 / 57.766%. The combination lowered structural Dice slightly compared with color alone, even though it found two and three additional damaged bottles.

## Five-product comparison

The table shows defective-photo hits and mean Dice per defective photo in percent. Means weight the reported category means by their numbers of defective photos. Each pair is seed 42 followed by seed 7.

| Method | Logical hits / 561 | Mean logical Dice | Physical hits / 432 | Mean structural Dice | Total hits / 993 | Mean combined Dice | Healthy alarms / 575 |
|---|---:|---:|---:|---:|---:|---:|---:|
| shared | 115 / 113 | 10.43 / 10.05 | 140 / 143 | 13.43 / 14.85 | 255 / 256 | 11.73 / 12.14 | 19 / 13 |
| point | 1 / 1 | 0.06 / 0.06 | 0 / 0 | 0.00 / 0.00 | 1 / 1 | 0.04 / 0.04 | 3 / 3 |
| distance | 158 / 158 | 17.45 / 17.45 | 27 / 27 | 2.86 / 2.86 | 185 / 185 | 11.10 / 11.10 | 21 / 21 |
| mix | 121 / 123 | 12.91 / 13.30 | 32 / 36 | 3.30 / 4.05 | 153 / 159 | 8.73 / 9.27 | 18 / 14 |
| context | 150 / 154 | 17.89 / 18.28 | 50 / 52 | 6.03 / 6.42 | 200 / 206 | 12.73 / 13.12 | 16 / 11 |
| excluded | 118 / 116 | 12.57 / 13.12 | 32 / 32 | 3.58 / 3.88 | 150 / 148 | 8.66 / 9.10 | 8 / 10 |
| plus_point | 116 / 114 | 10.49 / 10.11 | 140 / 143 | 13.43 / 14.85 | 256 / 257 | 11.77 / 12.17 | 22 / 16 |
| plus_distance | 184 / 183 | 18.82 / 18.55 | 155 / 159 | 14.47 / 15.76 | 339 / 342 | 16.93 / 17.34 | 38 / 33 |
| plus_mix | 173 / 175 | 16.67 / 16.78 | 159 / 165 | 14.89 / 16.68 | 332 / 340 | 15.89 / 16.74 | 35 / 27 |
| plus_context | 176 / 178 | 18.61 / 18.77 | 160 / 165 | 15.33 / 16.97 | 336 / 343 | 17.19 / 17.98 | 33 / 24 |
| plus_excluded | 171 / 168 | 16.30 / 16.69 | 160 / 164 | 15.23 / 16.77 | 331 / 332 | 15.84 / 16.72 | 27 / 22 |

Adding the variant-aware mixture model to color recovered 61 / 65 logical and 20 / 22 physical defects, at the cost of 14 / 11 additional healthy alarms. The simpler direct comparison found more logical defects, but produced more false alarms. The variant-aware combination had the highest mean combined Dice of the comparisons here. At 17.19 / 17.98%, it remains far from reliable localization.

### Where the model still fails

- Two chroma groups also passed the separation check for splicing connectors. The mixture network went from 4 / 5 logical hits to zero with those references. It also stopped flagging healthy connectors. A clear split in color is insufficient evidence that the split captures the relationship between parts. The other three collections used the original reference.

- With the same synthetic edits and training budget, single-position inputs produced only one logical hit and zero physical hits per run. An individual assignment can occur in a healthy photo, even when a whole area filled with that assignment would be unusual.
- The direct excess measurement is a strong baseline. The learned classifier improves some results, especially the area of damage localized on breakfast boxes. Across all 90 damaged boxes the color and mixture combination reached 49.094 / 48.311% pooled Dice, but its mean per photo was only 12.587 / 15.132%. Most damaged boxes still had no overlap.
- The extra warnings on pushpins need review. The neighborhood network added 18 logical hits per run, but combining it with color raised healthy alarms from 11 / 6 to 25 / 17. Structural Dice fell in both runs.
- The mixture model added no logical screw bag hits. A bag with three washers and one nut can still show familiar material in every local window. The next comparison should test whether counting learned object identities across the whole photo can recover this information without treating a damaged part as absent.

## Reproduction

All 270 rows from the initial comparison agreed with both expanded runs. The 30 color baseline rows also matched the earlier texture study. Only 24 of the 330 rows changed between the grouping methods, all for the two collections with accepted chroma splits. Combined hits, gains and losses equal the totals of the two anomaly groups. Every union preserved the baseline hits.

Run from the repository root. The program writes the number of accepted variant groups to standard error. Zero means it uses the full reference set.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MALLOC_ARENA_MAX=1 MALLOC_TRIM_THRESHOLD_=65536
.artifacts/vision/bin/python -B -m normal_parts.shared_patch_material \
  ~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} \
  .artifacts/five/{pushpins,splicing_connectors} | diff -u shared_patch_material_results.txt -
.artifacts/vision/bin/python -B -m unittest tests.test_shared_patch_material tests.test_shared_patch_grain
```
