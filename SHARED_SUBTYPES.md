# Learning substitutions from healthy inventories

The [moving detector](SHARED_ROAMING.md) discovered four recurring compact parts per bag. With four parts present, its missing-item check stays silent even if every part is the same kind.

## How the network learns the difference

For each detected center we measure how brightness changes from the center outward. The patch size comes from the earlier discovery step. We reuse the [inventory objective](SHARED_ROLES.md) on these new proposals. A network earns credit for telling individual parts apart and loses credit if the number in either group varies between healthy photos.

A split must contain two populated groups whose counts repeat across all 96 training and 60 validation photos. No type names or expected counts are provided. Both seeds learned two groups of two. When we shuffled the parts between training bags and tested the learned split on intact healthy sets, neither run accepted a split.

The first version sometimes confused a broken part with a different kind of part. We tested the following checks separately.

* **Raw** compares subgroup counts when the original detector finds a full set and the next candidate is no stronger than the healthy maximum.
* **Familiar** also checks that each profile resembles a healthy example and that the weakest detected part clears the fifth percentile of healthy sets. We exclude each training part from its own nearest-neighbor comparison.
* **Verified** adds a second network. It sees just one line from the center outward and predicts the group assigned from the whole part. We average its probabilities over 64 directions. If the weakest agreement falls below the fifth percentile of healthy sets, we withhold the substitution alarm.

Withholding an alarm leaves all previous predictions in place. A substitution marks the learned search area of a missing part. The detector cannot infer exactly where the missing part would have been.

## Results on 341 screw bag photos

Pairs show seeds 42 and 7. A hit means at least one predicted pixel overlaps the annotation.

| Check | Logical Dice | Logical hits / 137 | Mean logical Dice per photo | Structural Dice | Combined Dice |
|---|---:|---:|---:|---:|---:|
| Previous | 28.232 / 28.524% | 15 / 16 | 7.300 / 7.397% | 9.674 / 10.328% | 26.343 / 27.113% |
| Raw | 62.306 / 62.350% | 39 / 39 | 20.595 / 20.544% | 5.933 / 5.666% | 54.770 / 55.743% |
| Familiar | 62.306 / 62.350% | 39 / 39 | 20.595 / 20.544% | 7.089 / 6.941% | 56.145 / 57.166% |
| Verified | 62.306 / 61.219% | 39 / 38 | 20.595 / 19.980% | 9.674 / 10.328% | 58.083 / 58.091% |

One healthy photo out of 122 triggered an alarm throughout. Without the directional check, large erroneous regions on damaged bags reduced pooled structural Dice. The final check restored the prior structural scores and cost one logical hit in the second run compared with the familiar check. The improvement concentrates on large missing-part annotations. Both seeds still miss most logical photos.

This remains a normal-only adaptation experiment. The radial sampling design, confidence checks and area rule are engineered. Reviewing test errors informed the design. Only screw bags qualified for the moving inventory check. The other four products carry forward the previous results. The method has yet to learn separate families of elongated parts or localize small defects reliably.

## Reproduction

Run from the repository root. Replace verify with write to regenerate the archives.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for seed in 42 7; do
  python -B -m normal_parts.shared_subtypes_report verify "$seed" /data/juice_bottle /data/breakfast_box /data/screw_bag /data/pushpins /data/splicing_connectors
done
python -B -m unittest tests.test_shared_subtypes
```

The counts row reports the learned split and whether shuffling passed. Performance rows give seed, product, method, discovered total, logical Dice and hits, structural Dice and hits, combined Dice and healthy alarms. Recomputed rows append mean logical and structural Dice on defective images. The report refits eligibility on each collection and checks active baseline scores against the previous archive.
