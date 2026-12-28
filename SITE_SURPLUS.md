# Which parts are actually extra?

After the [rim check](SITE_RIM_GAP.md), several large screw-bag errors shared one cause. When the detector expected four compact parts and found five candidates, it often highlighted all five disks. A screw end or printed mark could trigger the same warning as a genuine extra component.

## Learn which group has too many members

Use the strongest recurring centers from every fourth healthy training photo. The existing neural partition model learns two groups by rewarding consistent counts within each photograph. Input features describe brightness, variation and edges at increasing distances from a center. Both runs learned a two-plus-two split that held on 59 of 60 healthy validation photographs. Require at least 95% agreement to enable the check.

For each group, learn the typical inner and outer radii from its median brightness profile. For an alert covering one extra disk, outline the rims of the overrepresented group. Compare each candidate with its closest healthy profile, including angular brightness variation. Use the maximum validation distance and central brightness as limits. If a candidate is unfamiliar, retain its warning unless the center is too bright to resemble a hole. Keep connected warnings that extend beyond the disks.

The two-group assumption, radial measurements, activation criteria and mask rules are engineered. Test errors informed these decisions. No product name, supplied component location or defect annotation enters the fit or prediction.

## Screw-bag replay

Pairs give seeds 42 and 7. Pooled scores include healthy false alarms.

| Stage | Logical Dice (%) | Structural Dice (%) | Combined Dice (%) |
|---|---:|---:|---:|
| Previous | 93.62 / 93.58 | 51.73 / 51.45 | 92.85 / 92.82 |
| Outline excess type when all candidates look familiar | 93.97 / 93.93 | 51.73 / 51.45 | 93.18 / 93.16 |
| Also review unfamiliar candidates | 94.00 / 93.96 | 55.85 / 55.44 | 93.35 / 93.33 |

In each run 13 logical and four structural predictions changed. On logical photos the detector captured 7,395 additional marked pixels while predicting 42,308 fewer pixels in total. On structural photos it removed 21,369 false-positive pixels and kept the same number of true positives. Mean structural Dice per damaged photo rose from 42.22% and 43.51% to 43.11% and 44.40%. Both runs still missed 25 of 82 damaged bags. Healthy alarms stayed at 13 and 14.

Without preserving attached warnings, structural Dice was slightly higher at 56.11% and 55.69%. That version lost 954 correctly marked pixels in logical photo 032. Preserving the connection recovered all 954 at the cost of 1,257 false positives in structural photo 014. Photo 066 still has no overlap with the actual foreign object.

## Verification

A fresh fit of this stage on healthy photos followed by rescanning all 341 bags reproduced both replay outputs for both seeds pixel for pixel (1,364 comparisons). Upstream masks were cached. With [earlier counts](SITE_REMAINDER.md) for the other four products, five-product pooled logical, structural and combined Dice reached 90.12 / 89.85%, 80.22 / 79.75% and 89.29 / 88.99%. Both runs still pass 12 of 15 product targets. These retrospective results need a full rerun and an independent blind evaluation.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m normal_parts.site_correspond_gate_check "$JUICE" "$BREAKFAST" "$BAGS" "$PINS" "$CONNECTORS" --surplus
python -m unittest tests.test_site_surplus
```
