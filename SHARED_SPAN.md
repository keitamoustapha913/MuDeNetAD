# What can two separated pieces tell us about their connection?

After the [presence experiment](SHARED_PRESENCE.md), connectors contributed 4.59 / 5.21 million incorrect logical pixels including healthy false alarms, the largest contribution in both runs. Local outlines missed most of the annotated area when spacing was abnormal. Some wrong combinations had perfectly familiar individual components.

## What the model learns

The [single-image inspector](normal_parts/shared_span.py) uses the existing foreground discovery procedure. It looks for a stable pair of large separated regions, rotates the image according to their dominant separation axis and checks for visible material between them. Only splicing connectors qualified among the five training collections.

- Healthy photographs supply typical component sizes, locations, minimum separation and connection thickness. We estimate a color threshold by Otsu's method on a central strip. Count, spacing and material coverage provide the first checks.
- The existing PositionNet searches cross-sections near both pieces for attachment positions that predict one another. PathNet learns lower and upper path quantiles from one endpoint at a time.
- ContextNet hides one of three observations at a time. Two describe component heights and the third describes the median color between them. It predicts the hidden observation from the others. A control independently permutes the second component and the color across training photos. Only the intact training selected predictive features at both seeds.
- A missing link supplies no reliable attachment coordinate. Feeding a zero into a model trained on known positions produced narrow warnings. We trained another PathNet with the position withheld throughout training. It estimates the range of plausible paths given only component size.

Only healthy examples enter fitting and calibration. The method still assumes two separated supports and uses hand-designed measurement and rendering rules. For instance, an unusually small separation marks the entire photograph. This convention accounts for much of the pooled score. No product names or product coordinates enter prediction.

## Connector results

Values show seeds 42 / 7. A hit means at least one correct pixel on a logical case. All six span variants left all 119 healthy connectors clear. The shuffled result equaled the position-only result on every photo by pixel counts.

| Stage | Logical Dice | Mean logical Dice | Hits / 108 | Structural Dice | Combined Dice |
|---|---:|---:|---:|---:|---:|
| Previous | 37.84 / 40.46 | 11.54 / 11.16 | 33 / 27 | 11.76 / 5.05 | 35.49 / 37.54 |
| Count, spacing and coverage | 81.04 / 81.06 | 32.93 / 32.96 | 46 / 46 | 8.86 / 8.86 | 76.61 / 76.62 |
| Add attachment position | 83.55 / 83.59 | 42.37 / 42.44 | 61 / 61 | 8.86 / 8.86 | 79.13 / 79.16 |
| Add masked relationship prediction | 84.16 / 84.19 | 51.55 / 51.61 | 80 / 80 | 10.46 / 10.41 | 79.24 / 78.93 |
| Allow one typical thickness of spacing variation | 84.16 / 84.19 | 51.55 / 51.61 | 80 / 80 | 15.07 / 14.57 | 80.93 / 80.62 |
| Also train with attachment hidden | 86.63 / 86.66 | 55.72 / 55.76 | 80 / 80 | 14.72 / 14.30 | 83.03 / 82.71 |

Structural photo 071 had a separation of about 320 pixels compared with a healthy minimum of 323.05. The tolerance avoided marking all 204,800 pixels. The hidden-position model improved logical outlines while slightly hurting physical localization relative to the tolerance alone. The shared model still misses 28 logical cases and performs poorly on small physical defects. We examined benchmark errors during development. These comparisons are retrospective.

## Five-product replay

Where the span detector is eligible we use its result even when empty. Falling back to earlier predictions on silent photos recovered two / one extra logical connector hits but restored six / ten healthy alarms. The other four products use archived predictions. No hybrid results enter this comparison.

| Metric | Before | After |
|---|---:|---:|
| Pooled logical Dice | 68.95 / 68.49 | 77.84 / 77.82 |
| Mean logical Dice per photo | 49.51 / 50.16 | 58.01 / 58.75 |
| Pooled structural Dice | 34.90 / 30.00 | 37.01 / 35.67 |
| Pooled combined Dice | 63.99 / 63.94 | 72.11 / 72.53 |
| Logical overlaps / 561 | 393 / 390 | 440 / 443 |
| Healthy alarms / 575 | 12 / 21 | 6 / 11 |

## Reproduce

Run in the vision environment. The [runner](normal_parts/shared_span_check.py) checks eligibility on all five collections. The first four variants were refit with the final two and reproduced their original per-photo counts. Counts do not establish bitwise mask identity.

```bash
set -o pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
roots=(~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
for seed in 42 7
do
    python -B -m normal_parts.shared_span_check "$seed" "${roots[@]}" | cmp - "shared_span_$seed.txt" || exit 1
done
python -B -m normal_parts.shared_span_report
python -B -m unittest tests.test_shared_span
```
