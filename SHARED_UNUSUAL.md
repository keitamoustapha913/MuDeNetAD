# Finding unusual rings and thin objects

Three missed screw bag defects looked enough like familiar parts to escape the earlier checks. A small opening, a repeating pattern around a rim and a thin foreign object each needed a different comparison.

The [inspector](normal_parts/shared_unusual.py) only acts when the earlier mask is empty. It compares opening contrast and angular texture against 624 profiles from 96 healthy training photos and 60 healthy validation photos. A third check looks for long, narrow groups of unusual colors where the neural part classifier sees little evidence of a familiar part. The measurements, margins and outline shapes are engineered. Test failures informed these choices.

| Check | Structural Dice, seed 42 | Seed 7 | Photos with overlap out of 82 |
|---|---:|---:|---:|
| [Previous](SHARED_ENDCAP.md) | 83.642% | 83.727% | 70 |
| Small opening alone | 83.899% | 83.983% | 71 |
| Repeating rim alone | 83.965% | 84.049% | 71 |
| Thin object alone | 83.997% | 84.081% | 71 |
| All three | 84.572% | 84.653% | 73 |

Each check recovered a different photo. Mean structural Dice per photo rose from 68.787% to 72.063% and from 68.283% to 71.559%. Both runs retained one alarm on 122 healthy photos and 100 logical hits on 137 photos. Nine damaged bags still had no overlap.

## Reproduction

The [report](normal_parts/shared_unusual_report.py) checks eligibility on all five healthy collections. Only screw bags qualify. It refits the earlier inspector, verifies its pooled scores and counts, and evaluates all 341 bag photos. Other products retain their archived scores.

```sh
for seed in 42 7; do
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B -m normal_parts.shared_unusual_report verify "$seed" \
    ~/Downloads/juice_bottle .artifacts/cross/breakfast_box .artifacts/cross/screw_bag \
    .artifacts/five/pushpins .artifacts/five/splicing_connectors
done
```

[Seed 42 report](shared_unusual_42.txt) · [Seed 7 report](shared_unusual_7.txt)
