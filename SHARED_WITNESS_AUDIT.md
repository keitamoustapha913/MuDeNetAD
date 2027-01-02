# Why does the distant patch predictor miss defects?

The [earlier model](SHARED_WITNESS.md) predicts the color and texture of one patch using eight other sites. We kept its predictions fixed and checked two decisions separately. Does any proposed patch touch a defect? Does the whole photo look unusual enough to show those patches to the inspector?

## Where detections disappear

Each pair gives seeds 42 and 7 on the same photographs. The three outcome rows sum to the number of defective photographs. One shared pixel counts as a touch, even when the predicted outline is poor.

| Outcome for the original neural predictor | Logical, of 561 | Physical, of 432 |
|---|---:|---:|
| Final mask touched the defect | 200 / 200 | 111 / 111 |
| Proposed patch touched the defect but the photo alarm stayed silent | 170 / 171 | 93 / 92 |
| No proposed patch touched the defect | 191 / 190 | 228 / 229 |

The strongest patch touched 231 / 228 logical and 93 / 93 physical defects before thresholding. This measure uses the first maximum in row order. It can count a photo where even that maximum fell below the patch cutoff.

| Product, seed 42 | Logical touches before → after photo alarm | Physical touches before → after photo alarm |
|---|---:|---:|
| Juice bottle | 127 → 104 | 64 → 39 |
| Breakfast box | 61 → 44 | 49 → 20 |
| Screw bag | 63 → 8 | 26 → 11 |
| Pushpins | 64 → 29 | 41 → 31 |
| Splicing connectors | 55 → 15 | 24 → 10 |

Even removing the photo alarm entirely would leave over half the physical defects untouched. For pushpins the single strongest patch touched only 3 of 81 damaged items in seed 42. A lower alarm limit alone cannot fix poor spatial ranking.

## Testing changes to the score

The [experiment](normal_parts/shared_witness_audit.py) uses the same settings on all five products. It repeats each change with a local mean predictor as a control. All fitting uses healthy photos.

* **White** estimates the covariance of the six prediction errors at each site on the second half of training. It subtracts the average error and whitens the residuals with a diagonal regularizer of 0.05. A color change that usually affects all channels together then contributes less than an unusual combination of changes of the same size.
* **Regional** computes the original smoothed error divided by its healthy site mean, applies log(1 + score), and averages over windows of width 1, 3 and 7. It standardizes each window using healthy validation statistics with a standard deviation floor of 0.15 and takes the strongest response. The alarm limit is the 95th percentile of validation maxima. The patch cutoff is half that limit. This comparison changes both scoring and the patch cutoff.
* **Both** applies regional scoring after whitening.
* **Split** uses the same combination with alternating validation photos assigned to two groups. The first sets scaling statistics, the second sets the alarm limit. This separates calibration roles and reduces the number of photos for each estimate.

| Neural predictor | Logical touches | Physical touches | Healthy alarms of 575 |
|---|---:|---:|---:|
| Original | 200 / 200 | 111 / 111 | 101 / 103 |
| White | 203 / 201 | 113 / 113 | 93 / 91 |
| Regional | 256 / 259 | 154 / 155 | 176 / 179 |
| Both | 264 / 267 | 183 / 187 | 184 / 190 |
| Split | 161 / 160 | 78 / 80 | 88 / 86 |

Whitening alone increased structural Dice on every product in both runs. For breakfast boxes it rose from 18.53 / 18.34% to 26.16 / 26.46%. The tradeoff was lower logical Dice on four products. The regional methods raised many more healthy alarms. Splitting calibration reduced alarms but also lost detections. No variant reached the research targets. The main inspector is unchanged.

The next useful comparison is to learn correspondences between moving parts across views. Fixed sites on bags can contain a screw in one view and background in another. This study does not establish that motion explains all remaining errors.

## Reproduction

The [report](shared_witness_audit_results.txt) preserves the 30 original score rows and their [column definitions](SHARED_WITNESS.md). Rows containing an anomaly type give peak touches, proposed touches, final touches, peak touches missed, proposed touches missed and photos without any proposed touch. The audit counts truth and total pixels per grid cell using the original nearest-neighbor resizing convention. Annotations enter only the evaluation. The benchmark has guided development.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .artifacts/vision/bin/python -B -m normal_parts.shared_witness_audit \
  ~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} \
  .artifacts/five/{pushpins,splicing_connectors} | diff -u shared_witness_audit_results.txt -
```
