# Is a connector missing, or are we looking at its other side?

The [earlier model](BRIDGE.md) used colour to find two ends and the material between them. A white wire could disappear from this view. A flipped connector could hide its coloured tabs. Either error could produce a large warning around a small defect.

## Learning a second view of the product

The same discovery procedure ran on all five sets of good photos at two training starts. Only the connectors had the required two separated supports with recurring attachment positions. The new stage learns three things from these photos.

* A neural classifier learns the texture of the two ends from the interiors of the detected supports. Background samples come from the image margins. The inputs measure brightness and contrast at three scales derived from the typical wire width. This lets the detector outline a connector whose tabs are hidden.
* The usual tab colour, spacing and terminal sizes give a frame for comparing individual rows. A local change can narrow the warning to one row. A widespread change can implicate the whole end.
* We follow the wire and straighten it into a strip. A [small convolutional network](normal_parts/strip.py) learns to locate artificial changes to normal strips. The largest responses on normal examples calibrate separate limits near the ends and in the middle.

Additional rules find continuous bright material and estimate the gap between two disconnected pieces. Parallel intact wires are excluded from the gap check. We can clear a warning covering over a quarter of the image when both bodies, an uninterrupted link and the earlier relationship check agree, and no new local warning was proposed. Whole-image alerts are protected. Thresholds, shape assumptions and the order of these checks are hand designed. Benchmark failures guided development.

We also search between the bodies for smaller regions that the texture model identifies as solid material. A separate check compares the heights of the coloured tabs and the body against the learned normal sizes. If both extend unusually far we mark the deformed body. The second check recovered a damaged connector in photo 023 that a narrower tab check missed.

## What improved?

Each pair shows training starts 42 and 7. The first four comparisons after the baseline test one group of changes at a time.

| Connector check | Structural Dice | Complete physical misses out of 85 |
|---|---:|---:|
| Previous | 39.71% / 35.93% | 54 / 55 |
| Continuous bright wire | 45.74% / 40.99% | 54 / 55 |
| Terminal surfaces | 61.89% / 57.29% | 43 / 43 |
| Gap between fragments | 39.89% / 40.05% | 49 / 52 |
| Neural strip with expanded edges | 40.37% / 40.76% | 38 / 36 |
| All local changes | 72.62% / 75.29% | 24 / 21 |
| Also confirm intact pairs | 87.56% / 86.72% | 24 / 21 |

The last step cleared a single good image, 098. Its earlier warning covered 101,924 and 76,124 healthy pixels. Pooled Dice includes false positives on good images, so one correction had a large effect. The detector raised no alarms on the 119 good connector photos in either run. The confirmation rule could suppress actual broad damage if it leaves a plausible pair and no local warning. It needs blind evaluation.

Mean structural Dice per damaged connector rose from 20.87% and 18.78% to 56.80% and 58.27%. Many small cracks and damaged edges still received no warning. Complete logical misses fell from 13 to 3 of 108 in both runs. The gap check alone recovered nine. Mean logical Dice per logical photo reached 81.41% and 81.43%.

A separate sum of the saved counts found 259,765 marked structural pixels, 216,872 and 217,366 correctly covered pixels and 235,626 and 241,559 predicted pixels. Repeating the new training stage produced byte-identical reports at each start across all 312 connector photos.

## Verification

Run `python -m normal_parts.bridge_surface_results` to replay the checks from saved candidate counts. To refit the new stage on good photos and replace its archive, run these commands from the repository root in the project environment.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
folder=$(mktemp -d)
for seed in 42 7; do
    for root in .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors} ~/Downloads/juice_bottle; do
        python -m normal_parts.bridge_surface_check "$root" "$folder" "$seed"
    done
done
python -m normal_parts.bridge_surface_results "$folder"
```

The previous stages are replayed from archived pixel counts. Reports include new calibration limits, strip confidence margins and candidate pixel counts. Matching reports do not establish that every pixel is identical or that performance will transfer to unseen products.
