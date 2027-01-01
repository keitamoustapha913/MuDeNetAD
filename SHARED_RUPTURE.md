# Finding a damaged partner after color detection fails

The [earlier inspector](SHARED_STRANDS.md) missed three damage photos where only one component passed the color detector. The [neural casing detector](SHARED_CASING.md) still found both outlines. The earlier presence check treated the second housing as intact because enough colored material remained.

## What changes?

The [partner review](normal_parts/shared_rupture.py) only acts on blank predictions with one color detection and two separate housing views. It uses the learned pair spacing to select the housing far from the color detection.

Two kinds of damage need different outlines. A chipped part loses color locally. A split can leave much of the color intact on both sides of a break. The review measures how many consecutive interior rows have almost no color across the band discovered by the [row model](SHARED_LATCH.md). It excludes the ends of the housing where background is common.

- For a gap longer than any in healthy training and validation views, it projects the whole housing using its observed height and the learned typical width.
- Otherwise it finds the majority color footprint in the 32 training views closest in height. It outlines the largest connected region where that color is missing.

The neural detector supplies the housing geometry. The gap test and the choice of outline are engineered. Neither the product name nor the affected side is an input.

## Evaluation

Each pair shows seeds 42 and 7. Both runs recovered three photos, bringing coverage to 45 of 85. Logical Dice stayed at 87.319 / 87.312% with zero healthy warnings out of 119.

| Outline | Structural Dice | Mean per damaged photo | Combined Dice |
|---|---:|---:|---:|
| Previous | 82.706 / 82.756% | 42.154 / 41.639% | 87.070 / 87.066% |
| Always local | 83.021 / 83.075% | 43.993 / 43.496% | 87.086 / 87.082% |
| Always whole | 81.778 / 81.825% | 43.611 / 43.096% | 87.003 / 86.999% |
| Healthy gap limit | 84.647 / 84.700% | 44.963 / 44.467% | 87.172 / 87.168% |

The largest healthy gap was four pixels in both runs. With seed 42, photos 016 and 018 had gaps of two and zero pixels. Their local outlines covered 682 of 867 and 502 of 949 defective pixels. The ten-pixel gap in photo 023 triggered a whole outline that covered 8,029 of 8,628 defective pixels, with 1,261 incorrect pixels.

The three affected photos are a small sample. The evaluation is retrospective, and the rule cannot recover damage if the housing detector also fails. The whole housing is a useful approximation for a split in this benchmark. Other annotation conventions may mark only the crack.

## Reproduction

The [report](normal_parts/shared_rupture_report.py) checks eligibility on all five collections. Only connectors qualify. Each run refits the earlier connector pipeline, checks aggregate results against the previous archive and evaluates all 312 connector photos. The other four scores carry forward. Column four of each active row records the largest healthy gap in pixels.

```sh
for seed in 42 7; do
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B -m normal_parts.shared_rupture_report verify "$seed" \
    ~/Downloads/juice_bottle .artifacts/cross/breakfast_box .artifacts/cross/screw_bag \
    .artifacts/five/pushpins .artifacts/five/splicing_connectors
done
```

[Seed 42 report](shared_rupture_42.txt) · [Seed 7 report](shared_rupture_7.txt)
