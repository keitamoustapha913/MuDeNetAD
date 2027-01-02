# Do learned totals help at the same false-alarm allowance?

The [patch tally](SHARED_PATCH_TALLY.md) found additional logical problems but its fallback raised 154 alarms on 575 healthy products. An extra check gets another chance to be wrong. Here we give each combined method a single decision about the whole photo.

## What changes

The [experiment](normal_parts/shared_tally_gate_report.py) preserves the earlier networks, bank and test photos. It verifies the previous matcher and both fallback reports, including their audit counts. The new checks split the 64 healthy training photos previously reserved for calibration into two groups. The first 32 estimate the covariance of matching errors and the overall scale of tally contributions. The next 32 establish each site's usual response and the median peak per photo. These scales are frozen before scoring validation photos. No product names or defect labels enter the model.

The [decision code](normal_parts/shared_tally_gate.py) compares six approaches. Match and count use the strongest site on the matching and tally maps respectively. Either takes the larger score at each site. Agreement takes their geometric mean. Total uses the overall tally deviation for the alarm and the tally map for the outline. Weighted multiplies the match peak by the square root of the relative tally deviation, keeping the match outline. The initial control uses the same tally network before training.

For each method we sort the scores of the healthy validation photos and select rank ceil(0.95 × (number of photos + 1)), counting from one. The photo score has to exceed that value. A site must exceed a quarter of the corresponding limit for map peaks. As a result, total and weighted can sound an internal alarm but return an empty mask. Reported false alarms count nonempty masks on healthy photos.

## What happened on the test photographs?

Pairs give seeds 42 and 7. A touch means at least one correct pixel. Results use the thresholds set on healthy validation images.

| Method | Logical touches of 561 | Physical touches of 432 | Healthy alarms of 575 |
|---|---:|---:|---:|
| Previous fallback | 337 / 339 | 197 / 195 | 154 / 154 |
| Match | 202 / 202 | 129 / 132 | 37 / 36 |
| Count | 241 / 212 | 85 / 65 | 73 / 84 |
| Either | 283 / 278 | 130 / 119 | 78 / 95 |
| Agreement | 253 / 231 | 103 / 83 | 53 / 49 |
| Total | 234 / 209 | 65 / 84 | 76 / 109 |
| Weighted | 231 / 235 | 130 / 143 | 60 / 83 |

All methods with a single threshold reduced healthy alarms compared with the previous fallback. All lost some detections. No method achieved the nominal 5% rate across the test set. Of the 60 / 83 weighted alarms, 43 / 53 were from pushpins alone. The rates on validation and test photos differ substantially.

## Separating ranking quality from threshold choice

For evaluation only, we count how many healthy test photos in the same category scored at least as high as each defective photo. We count a localized hit if that number is at most 5% of the healthy sample, rounded down, and the proposed outline touches the annotation. Ties count against the detector. This diagnostic uses healthy test labels and never supplies a decision threshold to the detector. It allows up to 26 higher or tied healthy scores across the five separate budgets (4, 5, 6, 6 and 5).

| Method | Logical touches at common allowance | Physical touches at common allowance |
|---|---:|---:|
| Match | 196 / 196 | 125 / 124 |
| Weighted with initial network | 216 / 203 | 149 / 147 |
| Weighted with trained network | 234 / 226 | 125 / 125 |
| Either with trained network | 244 / 219 | 83 / 63 |
| Agreement with trained network | 232 / 208 | 88 / 79 |

The weighted comparison keeps the proposed outline identical, so changes come from photo ranking alone. Learning the totals improves logical ranking over the initial network in both runs and worsens physical ranking. The largest logical gain over matching alone is on pushpins (28 / 28 to 51 / 52). Juice bottles lose five and six hits. This evidence supports investigating separate decisions for the two defect types.

## How accurate are the outlines?

Weighted results below use healthy validation thresholds. A higher number of touches can coincide with very little accurate pixel coverage.

| Product | Logical Dice | Structural Dice | Combined Dice |
|---|---:|---:|---:|
| Juice bottle | 61.80 / 61.69% | 49.24 / 46.91% | 60.14 / 59.83% |
| Breakfast box | 53.88 / 54.52% | 26.87 / 27.41% | 48.98 / 49.49% |
| Screw bag | 0.41 / 1.27% | 12.91 / 8.50% | 1.09 / 2.05% |
| Pushpins | 9.54 / 8.97% | 0.95 / 0.83% | 5.57 / 5.23% |
| Splicing connectors | 18.27 / 19.53% | 20.51 / 22.33% | 18.92 / 20.15% |

The experiment remains below the localization targets. The shared inspector stays unchanged. These comparisons use a retrospective benchmark.

## Reproduction

The [full report](shared_tally_gate_results.txt) uses the [audit columns](SHARED_WITNESS_AUDIT.md#reproduction). Rank rows give logical and physical touches under the common allowance. Stable denotes trained totals, except that stable_match uses only the matcher.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .artifacts/vision/bin/python -B -m normal_parts.shared_tally_gate_report \
  ~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} \
  .artifacts/five/{pushpins,splicing_connectors} | diff -u shared_tally_gate_results.txt -
```
