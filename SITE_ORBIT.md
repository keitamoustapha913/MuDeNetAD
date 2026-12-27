# Learning how many objects belong inside a region

After the [span experiment](SITE_SPAN.md), breakfast boxes were the last collection below 80% pooled combined Dice. Our [balance check](SITE_BALANCE.md) could miss three oranges in place of two oranges and a nectarine. When a fruit was missing, the model often highlighted the entire compartment.

## Discovery from normal photos

Reuse the single-group spatial route and the two balance networks. Require exactly one region meeting the previous validation criteria for coherent movement and conserved appearance. Only boxes qualified. The model receives no product names, fruit counts or compartment coordinates.

Find colorful objects by thresholding saturation inside that region. Estimate radius from the median largest inscribed circle in training photos. Search five multiples of the Otsu threshold from 1 down to 0.7. Greedily take peaks of the distance transform, suppressing neighbors within 1.45 radii. Prefer the setting with the most consistent count, requiring at least 95% agreement and between two and twelve objects. At the original threshold 331 of 351 training photos had three objects. At 0.85 times that threshold all 351 did, as did all 62 validation photos.

For missing objects, match visible centers to each training layout by minimum total distance. Vote with the unmatched positions of the 20 closest layouts. Keep pixels supported by at least five votes and reject gaps with over half their area still occupied by saturated material. Without this last check one normal box was flagged. If no objects are visible, propose the whole region.

## Recognizing a change in assortment

Measure color and local texture percentiles over the inner 80% of each radius. Search feature subsets and cluster counts for a repeated inventory. Two groups with counts two and one appeared in 70.66% of training photos. Use the provisional clusters and expected counts to train TypeNet, a neural classifier previously used for loose parts. Its loss penalizes both classification errors and differences in expected counts.

The full inventories matched on 57 and 59 of 62 validation photos. Require at least 90% agreement with the normal inventory for each fit. Both fits must agree on missing objects, extra objects or a collapse to one type. Preserve broad warnings exceeding 1.2 times the compartment area. A collapse to one type can fill a blank prediction only. This avoids overwriting a more specific damage warning. We abstain on partial type changes because the provisional labels are unreliable.

## Breakfast-box comparison

Pairs show upstream starts 42 and 7. The final decision uses both TypeNet fits in each run.

| Method | Logical Dice (%) | Structural Dice (%) | Combined Dice (%) | Good alarms |
|---|---:|---:|---:|---:|
| Previous | 81.92 / 81.86 | 65.37 / 64.59 | 78.98 / 78.68 | 4 / 4 |
| Count only | 82.77 / 82.72 | 65.37 / 64.59 | 79.57 / 79.27 | 4 / 4 |
| All individual inventory warnings | 82.73 / 84.04 | 53.61 / 61.75 | 76.65 / 79.72 | 7 / 6 |
| Agreement allowing replacement for uniform groups | 84.75 / 84.70 | 64.47 / 63.76 | 80.83 / 80.55 | 4 / 4 |
| Agreement preserving existing warnings for uniform groups | 84.74 / 84.69 | 65.37 / 64.59 | 81.13 / 80.82 | 4 / 4 |

Complete logical misses fell from five to three of 83. Mean logical Dice per defective box rose from 76.65 / 76.80 to 79.90 / 80.06. The two recovered cases had three oranges. A remaining weakness is counting overlapping objects. In logical example 068 the system failed to discover a fourth fruit.

Across five collections pooled logical Dice reached 85.60 / 85.50 and combined Dice 82.92 / 82.92. All five now exceed 80% on each of these measures. Structural Dice remained 56.71 / 57.48 with 254 / 245 complete misses. No collection passes 85% structural Dice in this experimental pipeline. The stronger standalone detector remains unchanged.

## Verification and limits

Run `python -m normal_parts.site_orbit_check` with the five product directories to refit using the previously recorded routing decisions. Run `python -m normal_parts.site_orbit_results` for the count, unrestricted and final comparisons. A separate live refit with `normal_parts.site_orbit.inspect` on all 275 box queries matched the archived blank-input decisions and the areas and overlaps of all 18 proposals. Replay uses actual incoming areas. Both starts share training data, provisional labels and agreement decisions.

The center search assumes compact saturated shapes. Thresholds, the candidate feature sets and replacement rules remain engineered. Benchmark errors informed the design, so these results need blind verification.
