# When the warning has the wrong outline

## Crushed material

The normal patch network learns which materials usually appear in each region. In several damaged breakfast boxes, most patches in a region looked wrong. Small islands still resembled normal food. This left holes in warnings on crushed material.

We tested a standard image operation called closing. It joins nearby pieces of a mask and fills gaps. We use it only in learned regions where a majority of pixels already look misplaced. New pixels stay inside the same region. The previous mask must exactly match the local material warning. This protects separate count, vacancy and surface predictions. The comparison also tests filling the entire region.

The stage audit uses the saved pixel counts to identify candidate matches. Two masks can have equal area and equal overlap without being identical. The integrated inspector compares actual masks. The final audit checks the counts from both paths.

## Stains on reflective objects

Bright metal, dark plastic and reflections have different normal color variation. We trained a small network on normal photographs to predict color given local brightness and texture. The inputs measure brightness at a pixel and the mean, contrast and variation in two neighborhoods. The outputs describe two expected color differences and their uncertainty, including how the differences vary together. The network learns by maximizing the probability of observed normal colors.

At inspection we compare actual and expected colors, accounting for the uncertainty. We average the signed deviations over three window sizes and compare each magnitude with its maximum on normal validation images. We require a peak above 1.5 times the validation maximum, follow connected pixels down to 0.6 times that maximum and keep individual pixels with a normalized deviation above three. These values are experimental choices.

A large metal part can also have unusual color. We preserve the earlier prediction whenever the [enlargement detector](MAGNIFIED_PARTS.md) confirms such a part. This check is active on the mobile inventory route.

## Results by training initialization

Fresh integrated fits reproduced the selected route and all three per-image pixel counts across 825 breakfast-box evaluations and 682 screw-bag evaluations.

| Product | Seed | Logical Dice | Structural before | Structural after | Combined Dice | Mean structural Dice | Structural misses |
|---|---:|---:|---:|---:|---:|---:|---:|
| Breakfast box | 42 | 86.70% | 86.04% | 86.75% | 86.76% | 41.95% | 38/90 |
| Breakfast box | 7 | 86.16% | 86.00% | 86.75% | 86.36% | 42.04% | 38/90 |
| Breakfast box | 13 | 84.77% | 84.51% | 85.44% | 85.21% | 40.00% | 39/90 |
| Screw bag | 42 | 96.54% | 64.32% | 65.29% | 95.95% | 49.33% | 27/82 |
| Screw bag | 7 | 96.30% | 64.20% | 66.84% | 95.67% | 50.15% | 27/82 |

### Choosing a material correction

Closing with widths 9, 25 and 51 improved structural Dice on all three fits. The widest option improved logical Dice in all three as well. Filling the entire region reached slightly higher structural scores but reduced logical Dice at seed 7 from 86.13% to 86.08%. We kept the 51-pixel closing. Seven damaged photos changed at each seed, all with some earlier overlap. The seed 13 result helped select the correction and is now part of development.

### Why protect large objects?

On bag 061 at seed 42 the earlier enlargement warning found 11,605 of 11,782 annotated pixels. The color check alone found only 6,329. Without the enlargement safeguard the pooled structural score fell to 63.35% at that seed. With it, both fits improved. On bag 047, both previous predictions were empty. The network recovered 115 and 100 of 290 affected pixels. No logical prediction or clean alarm changed on bags.

## How sensitive are these gains to individual photographs?

We compared the entire sequence of breakfast-box corrections since [the object comparison](OVERHANG.md) and the screw-bag changes since [the texture check](INVENTORY_TEXTURE.md). For each product we resampled good and damaged photographs separately 5,000 times, preserving group sizes and using exactly the same sampled photographs before and after each change. The interval covers the middle 95% of the resulting differences in pooled structural Dice.

| Product | Seed | Change in percentage points | Previously missed images recovered | New complete misses | Resamples above 85% |
|---|---:|---:|---:|---:|---:|
| Breakfast box | 42 | +0.29 to +1.81 | 3 | 0 | 73.52% |
| Breakfast box | 7 | +0.93 to +10.09 | 7 | 0 | 74.74% |
| Breakfast box | 13 | +0.16 to +2.28 | 5 | 0 | 53.88% |
| Screw bag | 42 | +0.24 to +2.26 | 2 | 0 | 0% |
| Screw bag | 7 | +0.69 to +5.21 | 1 | 0 | 0% |

These intervals measure sensitivity to the mix of photographs within the benchmark. We used the benchmark to develop the method, so the intervals cannot establish a production success rate.

## Evaluation scope

The region sizes, model inputs and decision rules are human choices informed by benchmark errors. The model learns from good photographs. The results are retrospective. Seed 13 is a further initialization on the same breakfast-box photographs.

## Reproduction

Set BOX and BAG to the dataset directories. Use separate output folders to keep each fit.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for seed in 42 7 13; do
    mkdir -p "$OUT/box"
    python -m normal_parts.majority_region_check "$BOX" "$seed" "$OUT/box-stage-$seed.json.xz"
    python -m normal_parts.repeated_inspector_check "$seed" "$BOX" "$OUT/box" --repair
done
for seed in 42 7; do
    mkdir -p "$OUT/bag"
    python -m normal_parts.chroma_context_check "$BAG" "$seed" "$OUT/bag-stage-$seed.json.xz"
    python -m normal_parts.repeated_inspector_check "$seed" "$BAG" "$OUT/bag" --repair
done
python -m unittest tests.test_region_repair tests.test_repair_audit
python -m normal_parts.region_repair_results --live normal_parts_region_repair_live.json.xz
python -m normal_parts.repair_audit
```

The two archives group the stage and integrated outputs by seed and then by dataset directory name. The last command checks the committed route and per-image truth, overlap and prediction counts.
