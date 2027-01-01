# Measuring each part before checking the pair

Both earlier runs missed all 24 logical screw bag photos numbered 089 through 112. Several examples contain an unusually short shaft. The [pair detector](SHARED_LENGTHS.md) checked for two copies of a familiar length. The [dense part fit](SHARED_RESIDUE.md) assigned one short and one long length before estimating each pose. Neither mechanism directly measured a tip that ended well before both familiar lengths.

## Learning the end of a shaft

The [independent measurement](normal_parts/shared_shortfall.py) starts at peaks in the existing neural head map. It searches directions using contrast between a central strip and its two flanks. It aligns a strip at each head without assigning a length. Distances use the width learned from healthy parts as a scale.

We generate provisional endpoint labels from sharp brightness changes near the two learned healthy lengths. A one-dimensional convolutional network learns where a shaft stops from six bands of brightness and six bands of fine texture. It learns on healthy images only. During inspection, it can predict a tip anywhere in its search interval. Early predictions must have strong head and shaft evidence and a brightness drop larger than any comparable early prediction on the healthy training and validation photos.

If the other piece appears long, the inspector extends the warning to the expected short length. Otherwise it extends to the longer length. This latter choice can overestimate damage when a companion is obscured. The check abstains on an existing warning or more than two strong head candidates.

## Comparisons

- **Direct** uses the strongest brightness drop to locate each tip.
- **Complete** uses the neural endpoint with the companion check. This is the prediction used by the inspector.
- **Fallback** substitutes the direct mask when the network returns no prediction.
- **Short** uses the same detections as fallback but always extends to the shorter normal length. Comparing these last two isolates the effect of using the companion.

Pairs show seeds 42 and 7. A hit means at least one correctly highlighted pixel.

| Method | Logical Dice | Mean Dice per logical photo | Hits out of 137 | Healthy alarms out of 122 |
|---|---:|---:|---:|---:|
| Prior | 92.195 / 91.337% | 58.996 / 59.814% | 100 / 100 | 1 / 1 |
| Direct | 92.336 / 91.446% | 67.542 / 66.126% | 118 / 114 | 1 / 1 |
| Complete | 92.322 / 91.441% | 67.668 / 66.476% | 119 / 115 | 1 / 1 |
| Short | 92.282 / 91.410% | 65.686 / 64.759% | 119 / 115 | 1 / 1 |
| Fallback | 92.316 / 91.441% | 67.668 / 66.476% | 119 / 115 | 1 / 1 |

Every new neural warning overlapped the actual defect. The neural version recovered one more logical photo per run than the direct measurement and slightly improved the mean per photo. The direct measurement scored slightly higher on pooled Dice. The fallback added an incorrect warning on photo 094 in seed 42. We chose the neural result for individual photo coverage. Both runs left all structural and healthy results unchanged.

The improvement depends on a visible head and a well aligned shaft. The strip geometry, early range, evidence cutoffs and companion rule are engineered. Test failures influenced development. These results do not establish blind generalization.

## Reproduction

The [report](normal_parts/shared_shortfall_report.py) checks for recurring moving parts in all five healthy collections. Only screw bags qualify. It refits the earlier inspector, checks its pooled metrics and counts against the [previous report](SHARED_EXPERTS.md) and evaluates all 341 bag photos. Other products retain their archived scores. Column four of active rows counts training strips.

```sh
for seed in 42 7; do
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B -m normal_parts.shared_shortfall_report verify "$seed" \
    ~/Downloads/juice_bottle .artifacts/cross/breakfast_box .artifacts/cross/screw_bag \
    .artifacts/five/pushpins .artifacts/five/splicing_connectors
done
```

[Seed 42 report](shared_shortfall_42.txt) · [Seed 7 report](shared_shortfall_7.txt)
