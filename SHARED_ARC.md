# Finding the missing piece of a broken rim

The [inventory review](SHARED_RERANK.md) recovered miscounted components but left all 82 damaged bags unchanged. On photo 023 the detector marked 1,021 pixels and missed every one of the 220 annotated pixels. On 032 it found 653 of 654 but marked 2,274. Both problems suggested learning which part of a circular boundary had disappeared.

## Learning from intact parts

The [new review](normal_parts/shared_arc.py) uses [gradient voting](normal_parts/peak_set.py) on every eighth healthy training image. It found four recurring centers at radius 10 on half-size images. On every fourth training image the [rim model](normal_parts/site_rim_gap.py) sampled brightness in 128 directions. The typical bright band ran from radius 13 to 25 at inspection resolution.

We trained a circular convolutional network to locate simulated low-contrast gaps in healthy profiles. A prediction must exceed the strongest average response on healthy validation examples. We also require at least three predicted directions to show less contrast than seen in calibration.

We accept gaps covering at most 60% of a typical rim. We fill empty predictions or replace warnings larger than both half a rim and twice the proposed gap, up to two rims. The half-rim safeguard preserved a better existing prediction on 039 in the second run. These rules were chosen after inspecting benchmark results. They can still overwrite unrelated defects and assume a roughly circular component.

## Results on 341 screw bags

Pairs give seeds 42 and 7. A complete miss means zero annotated pixels recovered.

| Review | Pooled structural Dice | Mean structural Dice per damaged photo | Complete misses of 82 | Healthy alarms of 122 |
|---|---:|---:|---:|---:|
| Previous | 76.84 / 74.46% | 60.42 / 57.92% | 16 / 18 | 3 / 5 |
| Network without contrast confirmation | 76.34 / 73.86% | 62.01 / 58.96% | 14 / 16 | 7 / 8 |
| With confirmation | 78.02 / 75.50% | 63.93 / 61.00% | 13 / 15 | 3 / 5 |

Both runs recovered 017, 023 and 029. On 023 the first run now captures 140 of 220 pixels with a 191-pixel prediction. On 032 both runs mark 718 pixels and capture 590. Tighter outlines cost some true pixels on 027 and 032. The first run also revised 028. All other predictions stayed unchanged. The remaining four categories use their archived results.

## Reproduce

Fresh fits of this stage reproduced every candidate record for both seeds. The live command additionally refits the preceding stages and checks predicted area and overlap for every photo. Set BAG to the extracted screw bag directory.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for seed in 42 7
do
  python -B -m normal_parts.shared_arc_check "$BAG" "$seed" --verify
  python -B -m normal_parts.shared_arc_live "$BAG" "$seed"
done
python -B -m normal_parts.shared_arc_report
python -B -m unittest tests.test_shared_arc
```
