# Does learning on other products help locate defects?

The [local patch detector](SHARED_PART_PATCH.md) found small marks on connector housings after another model found and aligned the two parts. We tested the same learning objective on whole photos of all five products. This removes the need to know which parts to align. It also removes a useful source of information about where a surface begins and ends.

This is a standalone diagnostic on all 1,568 benchmark photos. The separate five-product inspector and the saved connector masks remain unchanged. No product names or supplied geometry enter the networks. All methods use healthy examples of the target product for calibration. Excluding a product means leaving it out of the neural weight updates. It does not simulate inspection without any healthy target photos.

## What was held constant?

We used a 160-pixel long edge, preserving the aspect ratio. At each point we measured the average and standard deviation of each color channel in a three by three window. A model can see the six measurements directly or compare them with the same location in the first 96 healthy training photos. This comparison accounts for changes that normally occur together, such as all three color channels brightening. We regularized the local covariance and used its Cholesky factor to express the differences in units of normal variation.

Each method sets its own alarm threshold for each product using the largest response on healthy validation images, unless noted otherwise. A hit means that the resulting outline touched at least one annotated pixel. The reports also count peaks, where the strongest response landed on a defect before applying the threshold. A high peak count and a low hit count suggest that real changes often score below the most unusual healthy example.

## Comparing the same learning objective

The [first experiment](shared_patch_transfer_results.txt) samples 1,024 positions on each of the next 96 healthy training photos. The original measurements or their normalized differences enter a small neural network with horizontal and vertical position. The network distinguishes healthy examples from copies with random noise and, half the time, reassigned positions. We keep the 1,100 updates and batch size fixed. Networks trained on more products see more distinct examples.

We compare one network per product, one network for all five products and five networks that each exclude one target. The raw and normalized networks use matching sample locations. As a control, we take the length of the normalized difference vector directly. We average each score over three by three neighbors and grow warnings through connected points above half the alarm limit.

## When does the width of the neighborhood matter?

The [second experiment](shared_patch_variation_results.txt) keeps the direct distance and tests two changes. We estimate the maximum score at each location from the second group of 96 healthy training images and smooth it over five by five neighbors. Dividing by this value gives less weight to regions that often vary. Separately, we average scores over an 11 by 11 neighborhood to give more weight to changes that extend across an area.

| Method | Logical hits of 561 | Physical hits of 432 | Healthy alarms of 575 |
|---|---:|---:|---:|
| Direct distance | 49 | 8 | 7 |
| Adjust for local variation | 45 | 33 | 39 |
| Wider average | 89 | 19 | 7 |
| Adjust and average | 97 | 38 | 24 |
| Wider average, third-highest validation maximum | 153 | 53 | 42 |

On juice bottles the strongest direct response landed inside 113 of 142 logical defects. Only 18 crossed the threshold. Adjusting and averaging increased hits to 73 with no healthy bottle alarms. The same change on pushpins produced one logical hit and 11 healthy alarms. On breakfast boxes the wider average alone increased logical Dice from 34.893% to 48.087%. Lowering the threshold bought more hits at a substantial false alarm cost.

## Learning from simulated material movement

The [third experiment](shared_patch_extent_results.txt) takes 96 more healthy training photos per product. We copy a shifted elliptical area of measurements from another healthy photo of the same product. The training label is the edited area. Some copied material is visually compatible with its destination, so these labels are imperfect.

The network sees the direct and adjusted scores averaged over widths of 1, 5, 11 and 23 grid cells. Four more inputs divide each adjusted average by its largest healthy training value at that location. We take 256 edited and 256 unchanged points per training photo. A shared network learns for 500 updates to distinguish them. Its positive output defines the outline, and at least one point must exceed the healthy validation maximum and zero. The control uses only the 11-cell ratio and grows the outline down to half the threshold. The two runs use identical simulated changes with different initial weights and training batches.

## Results across five products

Pairs show seeds 42 and 7. The same 575 healthy photos appear in each comparison. The table counts them only once per run.

| Training and scoring method | Logical hits of 561 | Physical hits of 432 | Healthy alarms of 575 |
|---|---:|---:|---:|
| Raw measurements, local network | 20 / 12 | 68 / 78 | 44 / 19 |
| Raw measurements, shared network | 4 / 8 | 35 / 39 | 34 / 19 |
| Normalized differences, local network | 50 / 45 | 56 / 48 | 6 / 6 |
| Normalized differences, shared network | 31 / 33 | 16 / 12 | 24 / 38 |
| Normalized differences, target excluded | 20 / 23 | 14 / 18 | 4 / 11 |
| 11-cell ratio without a network | 119 | 43 | 24 |
| Simulated movement, shared network | 74 / 72 | 38 / 38 | 14 / 15 |
| Simulated movement, target excluded | 89 / 96 | 36 / 36 | 17 / 16 |

The following breakdown uses the simulated movement network trained on the other four products. Each target has its own healthy reference, normalization and threshold.

| Target | Logical hits | Pooled logical Dice | Healthy alarms |
|---|---:|---:|---:|
| Juice bottle | 52 / 58 of 142 | 44.369 / 48.311% | 0 / 0 |
| Breakfast box | 18 / 20 of 83 | 30.228 / 35.720% | 0 / 0 |
| Screw bag | 3 / 3 of 137 | 0.429 / 0.167% | 8 / 7 |
| Pushpins | 1 / 1 of 91 | 2.470 / 2.426% | 4 / 2 |
| Splicing connectors | 15 / 14 of 108 | 24.494 / 21.202% | 5 / 7 |

The network trained on four products located more logical defects than the initial contrast model. This comparison changes the inputs, the number of healthy photos and the training task. It cannot isolate the effect of simulated movement alone. The simple ratio found more defects than either movement network, with more false alarms. There is no consistent neural advantage here.

The main limitation is visible even before thresholding. On screw bags the strongest response of the excluded movement network touched the logical defect in only 13 / 12 of 137 photos. A lower threshold cannot improve that ranking. A useful next experiment would compare a part with similar parts throughout the photo, then measure how much of each kind is present. Fixed locations are unreliable for loose parts. The shared approach remains far below the localization targets. Benchmark feedback informed these comparisons, and the five familiar categories do not establish blind generalization.

## Reproduction

The first two reports independently calculate the same distance control. Their 15 rows agree for both seeds after removing the run labels. All reports use the same test split, and combined hit counts equal the sum of logical and physical hits.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MALLOC_ARENA_MAX=1 MALLOC_TRIM_THRESHOLD_=65536
roots=(~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
for study in transfer_report variation extent_report; do
    .artifacts/vision/bin/python -B -m "normal_parts.shared_patch_${study}" "${roots[@]}" |
        diff -u "shared_patch_${study%_report}_results.txt" -
done
.artifacts/vision/bin/python -B -m unittest tests.test_shared_patch_transfer tests.test_shared_patch_extent tests.test_shared_part_patch
```
