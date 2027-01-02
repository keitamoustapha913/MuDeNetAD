# Why did healthy pushpins trigger so many warnings?

The [learned region experiment](SHARED_DENSE_SLOTS.md) raised an alarm on 60 of 138 healthy pushpin photos in both runs. Adding 96 more healthy calibration photos did not change that count. We traced the warnings to the color measurements and tested the same corrections across all five products.

**Estimating lighting changes and sharing evidence between nearby colors cut healthy pushpin alarms from 60 to eight in both runs.** Across all products, healthy alarms fell from 62 / 70 to 11 / 14. Mean overlap improved on the full set of defective photos, but more pushpin defects went undetected. The main inspector stays unchanged.

## Why a tiny change mattered

The experimental model assigns each patch to the closest of 32 colors learned from healthy photos. A small increase in brightness can move a large part of a dark background into a neighboring color category. The detector then sees a shortage of one color and an excess of another.

For each healthy warning we inspected the group at its strongest point and recorded that group's largest standardized color change. A shortage of the same dark shade (red 23, green 22, blue 25) dominated 55 of 60 warnings in seed 42 and 44 of 60 in seed 7. A nearby brighter shade accounted for 15 more in seed 7. This identifies a common pattern at the warning location. It does not prove that lighting caused every false alarm.

We tested sensitivity directly by adding or subtracting two levels on a 0–255 scale to every channel of every healthy validation image after reducing it to patches. We clipped to the normal color range and kept the cutoff from the unmodified validation photos. Brightening alone caused all 69 pushpin photos to trigger in each run. These [controlled changes](shared_dense_tone_audit.txt) reuse calibration photos, so we also count alarms independently on the 575 healthy test photos.

| Method | Darker validation alarms of 305 | Brighter validation alarms of 305 | Healthy test alarms of 575 |
|---|---:|---:|---:|
| Original color counts | 120 / 138 | 147 / 211 | 62 / 70 |
| Nearby colors share evidence | 1 / 2 | 29 / 83 | 14 / 15 |
| Lighting correction and nearby colors | 0 / 0 | 1 / 0 | 11 / 14 |

Each pair shows seeds 42 and 7. The two brightness tests use the same underlying photos.

## What changed

1. **Estimate lighting from stable areas.** Rank patch locations by total color variance over the first 96 healthy training photos. At the least variable quarter, take the median difference from the healthy mean separately for each channel. Average the three offsets and subtract that single value across the photo. The operation runs independently on every photo, including the reference photos.
2. **Share evidence between similar shades.** Learn the palette on the corrected healthy examples. Each color shares its count with neighboring colors using Gaussian weights. Their width is half the median distance from a palette color to its nearest other color. The same weights map shortages and excesses back to patches.
3. **Keep the same comparison.** The shared grouping network and its assignments use the original healthy data. For each method we refit the relationships between regions and calibrate using only the highest healthy validation score. The earlier threshold and outline rules are unchanged.

The [width comparison](shared_dense_tones.txt) also tests the full and double median spacing. The [lighting comparison](shared_dense_light.txt) tests separate channel offsets and a single brightness offset. A [third experiment](shared_dense_exposure.txt) inflated the allowed variation according to how much healthy training counts changed under simulated shifts of one, two or four levels. With two levels, that reduced healthy alarms to 8 / 16 but lowered logical hits to 138 / 166. No product-specific geometry or test masks entered training.

## Did localization improve?

A hit requires any correct overlap with the actual defect. Mean combined Dice gives each of the 993 defective photos equal weight and scores misses as zero. It differs from pooled Dice, which gives large defects more influence.

| Method | Logical hits of 561 | Physical hits of 432 | Healthy alarms | Mean combined Dice |
|---|---:|---:|---:|---:|
| Original counts | 159 / 192 | 88 / 88 | 62 / 70 | 12.70 / 14.61% |
| Share nearby colors | 164 / 177 | 76 / 81 | 14 / 15 | 14.67 / 15.23% |
| Brightness correction alone | 136 / 186 | 56 / 72 | 10 / 49 | 11.96 / 14.72% |
| Brightness correction and nearby colors | 159 / 185 | 65 / 81 | 11 / 14 | 14.21 / 16.25% |
| Separate channel correction and nearby colors | 152 / 169 | 61 / 69 | 12 / 6 | 13.39 / 15.30% |

The single brightness correction with shared shades gave the following results.

| Product | Logical hits | Physical hits | Healthy alarms |
|---|---:|---:|---:|
| Juice bottle | 94 / 97 of 142 | 34 / 31 of 94 | 1 / 0 of 94 |
| Breakfast box | 37 / 52 of 83 | 12 / 26 of 90 | 1 / 2 of 102 |
| Screw bag | 0 / 1 of 137 | 6 / 7 of 82 | 0 / 2 of 122 |
| Pushpins | 9 / 13 of 91 | 3 / 4 of 81 | 8 / 8 of 138 |
| Splicing connectors | 19 / 22 of 108 | 10 / 13 of 85 | 1 / 2 of 119 |

Pushpin physical hits fell from 38 / 27 to 3 / 4. The original strongest point landed on damage in just 2 / 2 photos, and pooled physical Dice was only 0.37 / 0.33%. The corrected strongest point was right on 3 / 2 photos. Suppressing background warnings exposed how rarely this model actually identifies physical damage. The next priority is to separate moving objects from their backgrounds and check object presence before estimating damage.

## Reproduction

Run in the project environment from the repository root. Product order controls the shared training sequence.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
roots=(~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
for study in tones light exposure tone_audit
do
    python -m normal_parts.shared_dense_"$study" "${roots[@]}" > "$study.txt"
    diff -u "shared_dense_$study.txt" "$study.txt"
done
```

All 30 original-count rows matched the previous conditional slot report. These comparisons used the development benchmark to diagnose errors. Independent evaluation is still needed.
