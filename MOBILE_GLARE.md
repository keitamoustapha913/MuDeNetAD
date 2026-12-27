# Distinguishing a narrow reflection from a change across a whole part

The [previous experiment](MOBILE_FRAGMENT.md) found that looking for bright areas across a photograph raised false alarms on good bags. A thin reflection can be just as bright as a damaged surface. The distinguishing evidence was how much of a component's width was bright at once.

## What the inspector measures

1. Use the neural texture mask to locate elongated regions. Align each region along its principal axis so that a tilted part can be compared with a horizontal one.
2. Orient the aligned crops by their brighter end. From their median appearance, learn where the end gives way to the narrower body and estimate the width of its bright central region.
3. Smooth along the length of the part. At each position, measure the darkest point across the central band. A narrow reflection leaves darker material beside it. Brightness across the whole band raises even the minimum.
4. Compare the strongest response with the maximum observed on 360 training and 60 validation photographs. Only fill an empty prediction. Follow the connected bright interval around the peak and map its outline back onto the photograph.

The foreground model and typical dimensions come from good examples. Region selection, relative widths, orientation and the rectangular outline remain engineered choices. The method assumes separated elongated parts with a distinctive end. It will not recover defects outside the selected regions.

## Results on screw bags

| Method | Structural Dice, seed 42 | Seed 7 | Complete misses out of 82, seeds 42 and 7 |
|---|---:|---:|---:|
| Previous result | 80.29% | 79.46% | 17 and 18 |
| Mean across the width | 80.74% | 79.92% | 15 and 16 |
| Minimum, 20% of the rise above baseline | 80.89% | 80.09% | 14 and 15 |
| Minimum, 50% | 81.06% | 80.10% | 14 and 15 |
| Minimum, 35% | **80.98%** | **80.18%** | **14 and 15** |

The 35% setting kept the stronger result across the two runs when judged by the lower of their scores. The stricter 50% setting was slightly better on seed 42 but dropped correct overlap on one seed 7 image from 791 to 477 pixels. All three settings recovered the same three previously missed photographs. At 35%, mean Dice per damaged bag rose from 61.64% to 64.65% and from 60.61% to 63.69%. The check left logical and good-image predictions unchanged. It would have replaced some valid warnings without the empty-prediction guard.

The median profiles gave end lengths of 27 and 26 pixels and a central width of 13 pixels in both runs. Two independently fitted sets of saved neural models reproduced the same 420 normal scores and 341 test records per seed, including overlap counts. Other products retain their earlier predictions in the five-product replay. Test failures informed the design, and three recovered cases give limited evidence about unseen examples.

## Reproduce

Run from the repository root in the vision environment.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for seed in 42 7; do
    python -m normal_parts.mobile_glare_check .artifacts/cross/screw_bag /tmp/glare "$seed"
done
python -m normal_parts.mobile_glare_results /tmp/glare
python -m unittest tests.test_mobile_glare
```

Omit the directory argument to replay the committed counts without refitting.
